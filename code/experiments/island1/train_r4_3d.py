#!/usr/bin/env python3
"""R4.0/R4.1 training entry point on the frozen PHerc1667 split.

R4.0 = PHerc1667 train seed rows only; R4.1 = train seed + grown rows.
Validation is PHerc1667 seed-only; PHerc0139 holdout is never loaded here.
The model uses native ``stos`` (no checkpointing) with real voxel spacing and
intra-crop ``view`` standardization.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from vesuvius.ink_detection.stos.data import (
    ScrollSpec,
    ScribbleCropDataset,
    collate_crops,
    load_labels,
    prepare_batch_on_device,
)
from vesuvius.ink_detection.stos.model import (
    ink_loss,
    sample_field_batch,
    save_checkpoint,
    stos,
    stos_config,
    teacher_copy,
    update_ema,
)
from vesuvius.ink_detection.stos.train import build_optimizer
from vesuvius.ink_detection.volume_io import get_remote_stats, reset_remote_stats

from split_guard import (
    EXPECTED_LABELS_SHA256,
    EXPECTED_SPLIT_SHA256,
    LABELS_PATH,
    SPLIT_PATH,
    build_training_tables,
    load_split,
    write_training_parquet_streamed,
)

URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr"
DEFAULT_ROOT = Path("G:/Papyrus/data/cycle4/r4_smoke")
VRAM_GATE_GB = 15.0


class GpuPeakMonitor(threading.Thread):
    """Background total-GPU-used sampler (NVML with nvidia-smi fallback)."""

    def __init__(self, device_index: int, interval: float = 0.05) -> None:
        super().__init__(daemon=True)
        self.device_index = int(device_index)
        self.interval = float(interval)
        self.peak_mb = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._nvml = None
        self._handle = None
        self._nvidia_smi = shutil.which("nvidia-smi")
        if self.device_index >= 0:
            try:
                import pynvml

                pynvml.nvmlInit()
                self._nvml = pynvml
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
                self.interval = min(self.interval, 0.02)
            except Exception:
                self._nvml = None
                self._handle = None

    def _used_mb(self) -> int | None:
        if self._nvml is not None and self._handle is not None:
            try:
                info = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                return int(info.used // (1024 * 1024))
            except Exception:
                pass
        if self._nvidia_smi:
            try:
                out = subprocess.check_output(
                    [
                        self._nvidia_smi,
                        f"--id={self.device_index}",
                        "--query-gpu=memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=3,
                    stderr=subprocess.DEVNULL,
                ).strip()
                if out:
                    return int(out.splitlines()[0].strip())
            except (subprocess.SubprocessError, OSError, ValueError):
                pass
        return None

    def run(self) -> None:
        while not self._stop.is_set():
            used = self._used_mb()
            if used is not None:
                with self._lock:
                    self.peak_mb = max(self.peak_mb, used)
            self._stop.wait(self.interval)

    def snapshot(self) -> int:
        with self._lock:
            return int(self.peak_mb)

    def stop(self) -> None:
        self._stop.set()
        self.join(timeout=5.0)
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml = None
            self._handle = None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("r4.0", "r4.1"), default="r4.0")
    parser.add_argument("--updates", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--view-side", type=int, default=96)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-queries", type=int, default=4096)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_ROOT / "cache")
    parser.add_argument("--val-cache-dir", type=Path, default=None)
    parser.add_argument("--cache-max-gb", type=float, default=50.0)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_ROOT / "run")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--spacing-um", type=float, default=2.399)
    parser.add_argument("--standardization", choices=("view",), default="view")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--audit-every", type=int, default=0)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--val-patch-side", type=int, default=512)
    parser.add_argument("--val-max-tiles", type=int, default=None)
    parser.add_argument("--val-bootstrap-draws", type=int, default=1000)
    parser.add_argument("--val-bootstrap-seed", type=int, default=13)
    parser.add_argument("--split-json", type=Path, default=SPLIT_PATH)
    parser.add_argument("--labels", type=Path, default=LABELS_PATH)
    return parser.parse_args(argv)


def _write_parquet(table: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression="snappy")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.updates < 1 or args.batch_size < 1:
        raise ValueError("updates and batch-size must be positive")
    if args.view_side <= 0 or args.view_side % 32 != 0:
        raise ValueError("view_side must be a positive multiple of 32")
    if args.spacing_um <= 0:
        raise ValueError("spacing_um must be positive")
    if args.workers != 0:
        raise ValueError(
            "workers must be 0 for now: cross-process disk cache quota/eviction and "
            "remote_stats accounting are process-local"
        )
    if args.audit_every < 0:
        raise ValueError("audit-every must be nonnegative")
    run_dir = args.run_dir.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    val_cache_dir = (args.val_cache_dir or args.cache_dir).expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    val_cache_dir.mkdir(parents=True, exist_ok=True)

    started = time.time()
    reset_remote_stats()
    split = load_split(args.split_json, labels_path=args.labels, verify_hashes=True)
    split_dir = run_dir / "split_data"
    train_path = split_dir / f"{args.mode}_train.parquet"
    val_path = split_dir / f"{args.mode}_validation.parquet"
    streamed_r4_1_info: dict[str, Any] | None = None
    if args.mode == "r4.1":
        streamed_r4_1_info = write_training_parquet_streamed(
            args.mode, args.split_json, args.labels, train_path, val_path, split=split
        )
        train_rows = int(streamed_r4_1_info["train"]["rows"])
        train_points = int(streamed_r4_1_info["train"]["points"])
        val_points = int(streamed_r4_1_info["validation"]["points"])
        val_rows = int(streamed_r4_1_info["validation"]["rows"])
        train_scrolls = list(streamed_r4_1_info["train"]["scrolls"])
        val_scrolls = list(streamed_r4_1_info["validation"]["scrolls"])
    else:
        train_table, val_table = build_training_tables(
            args.mode, args.split_json, args.labels, split=split
        )
        _write_parquet(train_table, train_path)
        _write_parquet(val_table, val_path)
        # Keep counts without materializing points as Python objects.
        train_rows = train_table.num_rows
        train_points = int(pc.sum(pc.list_value_length(train_table["points_zyx"])).as_py() or 0)
        val_points = int(pc.sum(pc.list_value_length(val_table["points_zyx"])).as_py() or 0)
        val_rows = val_table.num_rows
        train_scrolls = sorted(str(v) for v in pc.unique(train_table["scroll"]).to_pylist())
        val_scrolls = sorted(str(v) for v in pc.unique(val_table["scroll"]).to_pylist())
        del train_table, val_table
        gc.collect()
    if train_scrolls != ["PHerc1667"] or val_scrolls != ["PHerc1667"]:
        raise RuntimeError(f"unsafe train/val scrolls: train={train_scrolls} val={val_scrolls}")
    if "PHerc0139" in train_scrolls or "PHerc0139" in val_scrolls or "PHercParis4" in train_scrolls or "PHercParis4" in val_scrolls:
        raise RuntimeError("forbidden PHerc0139/Paris4 row in train or validation")

    split_report = {
        "split_json": str(args.split_json),
        "split_sha256": EXPECTED_SPLIT_SHA256,
        "split_core_sha256": split["split_core_sha256"],
        "labels_path": str(args.labels),
        "labels_sha256": EXPECTED_LABELS_SHA256,
        "mode": args.mode,
        "train": {"rows": train_rows, "points": train_points, "scrolls": train_scrolls},
        "validation": {"rows": val_rows, "points": val_points, "scrolls": val_scrolls},
        "pherc0139_in_train_or_val": False,
        "paris4_in_train_or_val": False,
        "train_parquet": str(train_path),
        "validation_parquet": str(val_path),
        "validation_usage": "kept for internal PHerc1667 model selection; never loaded into optimizer or normalization",
    }
    if streamed_r4_1_info is not None:
        split_report["streamed_r4_1"] = True
        split_report["compact_cells"] = True
    (run_dir / "split_report.json").write_text(json.dumps(split_report, indent=2), encoding="utf-8")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats(device)
        device_name = torch.cuda.get_device_name(device)
    else:
        device_name = "cpu"
    torch.manual_seed(args.seed)

    # P2 guard: the requested physical spacing must match the frozen PHerc1667 URL.
    from vesuvius.ink_detection.volume_io import open_volume

    volume_probe = open_volume(
        URL, 0, cache_dir=str(cache_dir), cache_max_gb=args.cache_max_gb
    )
    try:
        url_spacing_um = volume_probe.spacing_um
    finally:
        close_probe = getattr(volume_probe, "close", None)
        if callable(close_probe):
            close_probe()
    if url_spacing_um is None or not np.isfinite(float(url_spacing_um)):
        raise RuntimeError("PHerc1667 URL did not expose a finite voxel spacing")
    if abs(float(url_spacing_um) - float(args.spacing_um)) > 1e-3:
        raise RuntimeError(
            f"spacing mismatch: requested {args.spacing_um} um, URL reports {url_spacing_um} um"
        )

    # Explicit guard on the label source loaded by the dataset.
    if args.mode == "r4.1":
        # Avoid loading 104M points twice: check both classes from row labels.
        guard_table = pq.read_table(train_path, columns=["label"])
        guard_labels = {str(v) for v in pc.unique(guard_table["label"]).to_pylist()}
        del guard_table
        if not ("ink" in guard_labels and (guard_labels - {"ink"})):
            raise RuntimeError(
                f"training parquet must contain both ink and negative rows, labels={sorted(guard_labels)}"
            )
    else:
        _guard_labels = load_labels(train_path, scroll="PHerc1667", tube_radius=1.0)
        if not (bool(_guard_labels.ink_N.any()) and bool((~_guard_labels.ink_N).any())):
            raise RuntimeError(
                f"training parquet must contain both ink and negative voxels, categories={_guard_labels.anchor_categories_C.tolist()}"
            )
        del _guard_labels
    spec = ScrollSpec(
        name=f"PHerc1667_{args.mode}",
        volume=URL,
        labels=str(train_path),
        scroll="PHerc1667",
        resolution=0,
        cache_dir=str(cache_dir),
        cache_max_gb=args.cache_max_gb,
    )
    config = stos_config(
        view_side=args.view_side,
        field_stride=4,
        net="residual",
        widths=(16, 32, 64, 128, 160, 160),
        field_width=48,
        ink_head="prototypes",
        norm="spacing",
        standardization=args.standardization,
        attention=0,
    )
    student = stos(config).to(device)
    teacher = teacher_copy(student)
    teacher.requires_grad_(False)
    optimizer = build_optimizer(
        student,
        argparse.Namespace(
            learning_rate=args.learning_rate,
            beta2=0.99,
            weight_decay=0.04,
        ),
        fused=device.type == "cuda",
    )
    for group in optimizer.param_groups:
        group["lr"] = args.learning_rate

    start_update = 0
    resume_loaded_from: str | None = None
    if args.resume:
        candidates = []
        for path in run_dir.glob("checkpoint-*.pt"):
            suffix = path.stem.split("-")[-1]
            if suffix.isdigit():
                candidates.append((int(suffix), path))
        if not candidates:
            raise FileNotFoundError(f"--resume: no checkpoint-*.pt in {run_dir}")
        _, resume_path = max(candidates)
        payload = torch.load(resume_path, map_location="cpu", weights_only=False)
        start_update = int(payload["update"])
        expected_meta = {
            "mode": args.mode,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "view_side": args.view_side,
            "spacing_um": args.spacing_um,
            "standardization": args.standardization,
        }
        mismatches = {
            key: (payload.get(key), expected)
            for key, expected in expected_meta.items()
            if key in payload and payload.get(key) != expected
        }
        if mismatches:
            raise ValueError(
                f"--resume checkpoint {resume_path.name} hyperparameter mismatch: {mismatches}"
            )
        if start_update > args.updates:
            raise ValueError(
                f"--resume checkpoint {resume_path.name} at update {start_update} > --updates {args.updates}"
            )
        if start_update == args.updates and not args.validate:
            raise ValueError(
                f"--resume checkpoint {resume_path.name} is already at update {start_update}; pass --validate to validate only"
            )
        student.load_state_dict(payload["student"])
        teacher.load_state_dict(payload["teacher"])
        optimizer.load_state_dict(payload["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        resume_loaded_from = str(resume_path)
        del payload

    dataset = ScribbleCropDataset(
        [spec],
        view_side=config.view_side,
        field_stride=config.field_stride,
        max_queries=args.max_queries,
        tube_radius=1.0,
        papyrus_threshold=0.25,
        ink_anchor_share=0.5,
        ink_loss_share=0.5,
        compact_cells=(args.mode == "r4.1"),
        augment=not args.no_augment,
        seed=args.seed + start_update,
        rank=0,
        world_size=1,
        shared_volumes=None,
    )
    loader_kwargs: dict[str, Any] = {
        "batch_size": args.batch_size,
        "num_workers": 0,
        "collate_fn": collate_crops,
        "pin_memory": device.type == "cuda",
    }
    loader = DataLoader(dataset, **loader_kwargs)
    batches = iter(loader)
    dev_aug_gen = torch.Generator(device=device).manual_seed(args.seed + 7919 + start_update)

    checkpoint_extra = {
        "split_report": split_report,
        "spacing_um": args.spacing_um,
        "standardization": args.standardization,
        "mode": args.mode,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "view_side": args.view_side,
        "planned_updates": args.updates,
        "ema_momentum": 0.994,
        "optimizer_beta2": 0.99,
        "weight_decay": 0.04,
        "val_patch_side": args.val_patch_side,
    }
    monitor = GpuPeakMonitor(
        (device.index if device.index is not None else 0) if device.type == "cuda" else -1
    )
    if device.type == "cuda":
        monitor.start()
    existing_checkpoints: list[tuple[int, str]] = []
    if args.resume:
        for path in run_dir.glob("checkpoint-*.pt"):
            suffix = path.stem.split("-")[-1]
            if suffix.isdigit():
                existing_checkpoints.append((int(suffix), str(path)))
    checkpoint_paths: list[str] = [
        path for _, path in sorted(existing_checkpoints)
    ]
    saved_final = start_update >= args.updates and (run_dir / f"checkpoint-{args.updates}.pt").exists()
    if start_update >= args.updates and not saved_final:
        raise FileNotFoundError(
            f"final checkpoint missing for completed run: {run_dir / f'checkpoint-{args.updates}.pt'}"
        )
    records: list[dict[str, Any]] = []
    jsonl_path = run_dir / "updates.jsonl"
    if args.resume:
        kept_lines: list[str] = []
        if jsonl_path.exists():
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    prior = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if int(prior.get("update", 0)) <= start_update:
                    records.append(prior)
                    kept_lines.append(line + "\n")
        jsonl_path.write_text("".join(kept_lines), encoding="utf-8")
    else:
        jsonl_path.write_text("", encoding="utf-8")
    json_log = jsonl_path.open("a", encoding="utf-8")
    raw_batch = batch = field = features = loss = spacing_V = None
    train_started = time.time()
    try:
        for update in range(start_update, args.updates):
            remote_before = get_remote_stats()
            t0 = time.time()
            raw_batch = next(batches)
            t_data = time.time()
            batch = prepare_batch_on_device(
                raw_batch,
                device=device,
                view_side=config.view_side,
                augment=not args.no_augment,
                device_generator=dev_aug_gen,
                stager=None,
            )
            t_prep = time.time()
            audit_step = update < 2 or (
                args.audit_every > 0 and (update + 1) % args.audit_every == 0
            )
            optimizer.zero_grad(set_to_none=True)
            spacing_V = torch.full(
                (batch["ct_VDHW"].shape[0],),
                args.spacing_um,
                dtype=torch.float32,
                device=device,
            )
            autocast_device = "cuda" if device.type == "cuda" else "cpu"
            with torch.autocast(
                device_type=autocast_device,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                field = student(batch["ct_VDHW"], batch["valid_VDHW"], spacing_V)
                features = sample_field_batch(field, batch["voxel_VQ3"], config.field_stride)
                loss = ink_loss(
                    student.ink,
                    features.flatten(0, 1),
                    batch["ink_VQ"].flatten(0, 1),
                    batch["weight_VQ"].flatten(0, 1),
                )
            loss_value = float(loss.detach().float().item())
            if not np.isfinite(loss_value):
                raise FloatingPointError(f"non-finite loss at update {update}: {loss_value}")
            loss.backward()
            grad_norm: float | None = None
            if audit_step:
                grads = [p.grad.detach() for p in student.parameters() if p.grad is not None]
                grad_norm = float(
                    torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads))).item()
                ) if grads else 0.0
                if not np.isfinite(grad_norm) or grad_norm <= 0.0:
                    raise RuntimeError(f"invalid gradient norm at update {update}: {grad_norm}")
            p_before = [p.detach().clone() for p in student.parameters()] if audit_step else None
            optimizer.step()
            update_ema(teacher, student, momentum=0.994)
            weight_delta: float | None = None
            if audit_step:
                assert p_before is not None
                with torch.no_grad():
                    diffs = torch._foreach_sub(
                        [p.detach() for p in student.parameters()], p_before
                    )
                    norms = torch._foreach_norm([d.float() for d in diffs])
                    weight_delta = float(torch.linalg.vector_norm(torch.stack(norms)).item())
                del p_before, diffs, norms
                if not np.isfinite(weight_delta) or weight_delta <= 0.0:
                    raise RuntimeError(f"invalid weight delta at update {update}: {weight_delta}")
            remote_after = get_remote_stats()
            record = {
                "update": update + 1,
                "loss": loss_value,
                "queries": int(batch["queries"]),
                "views": int(batch["ct_VDHW"].shape[0]),
                "voxels": int(batch["ct_VDHW"].numel()),
                "spacing_V": args.spacing_um,
                "standardization": args.standardization,
                "audited": bool(audit_step),
                "grad_norm": grad_norm,
                "weight_delta_l2": weight_delta,
                "data_seconds": round(t_data - t0, 3),
                "prepare_seconds": round(t_prep - t_data, 3),
                "total_seconds": round(time.time() - t0, 3),
                "remote_delta": {
                    key: round(remote_after.get(key, 0.0) - remote_before.get(key, 0.0), 6)
                    for key in remote_after
                },
            }
            records.append(record)
            json_log.write(json.dumps(record, ensure_ascii=False) + "\n")
            json_log.flush()
            print(json.dumps(record), flush=True)
            if args.checkpoint_every > 0 and (update + 1) % args.checkpoint_every == 0:
                ckpt = run_dir / f"checkpoint-{update + 1}.pt"
                save_checkpoint(
                    ckpt,
                    student,
                    teacher,
                    optimizer,
                    update + 1,
                    extra=checkpoint_extra,
                )
                checkpoint_paths.append(str(ckpt))
                if update + 1 == args.updates:
                    saved_final = True
    except BaseException:
        json_log.close()
        if device.type == "cuda":
            monitor.stop()
        raise
    json_log.close()

    train_seconds = time.time() - train_started
    if not saved_final:
        ckpt = run_dir / f"checkpoint-{args.updates}.pt"
        save_checkpoint(
            ckpt,
            student,
            teacher,
            optimizer,
            args.updates,
            extra=checkpoint_extra,
        )
        checkpoint_paths.append(str(ckpt))
        saved_final = True
    validation_report: dict[str, Any] | None = None
    try:
        if args.validate:
            raw_batch = batch = field = features = loss = spacing_V = None
            dataset = None
            loader = None
            batches = None
            dev_aug_gen = None
            del student, teacher, optimizer
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            from r4_eval import evaluate_partition

            final_checkpoint = run_dir / f"checkpoint-{args.updates}.pt"
            if not final_checkpoint.exists():
                raise FileNotFoundError(f"final checkpoint missing: {final_checkpoint}")
            validation_report = evaluate_partition(
                "validation",
                final_checkpoint,
                URL,
                split_path=args.split_json,
                labels_path=args.labels,
                cache_dir=val_cache_dir,
                cache_max_gb=args.cache_max_gb,
                patch_side=args.val_patch_side,
                max_tiles=args.val_max_tiles,
                bootstrap_draws=args.val_bootstrap_draws,
                bootstrap_seed=args.val_bootstrap_seed,
                batch_size=args.batch_size,
                spacing_um=args.spacing_um,
                device=str(device),
                weights="teacher",
                out_path=run_dir / "validation_eval.json",
            )
    finally:
        peak_gpu_gb = (
            monitor.snapshot() * 1024 * 1024 / 1e9 if device.type == "cuda" else 0.0
        )
        if device.type == "cuda":
            monitor.stop()
    peak_alloc = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
    peak_reserved = torch.cuda.max_memory_reserved(device) / 1e9 if device.type == "cuda" else 0.0
    settings_payload = asdict(config)
    settings_payload.update({
        "spacing_um": args.spacing_um,
        "standardization": args.standardization,
        "mode": args.mode,
        "validation_eval": "validation_eval.json" if validation_report is not None else None,
        "val_patch_side": args.val_patch_side,
        "val_cache_dir": str(val_cache_dir),
    })
    (run_dir / "settings.json").write_text(json.dumps(settings_payload, indent=2), encoding="utf-8")
    torch_vram_pass = bool(max(peak_alloc, peak_reserved) <= VRAM_GATE_GB)
    gpu_total_vram_pass = bool(
        device.type != "cuda"
        or (peak_gpu_gb <= VRAM_GATE_GB and peak_gpu_gb > 0.0)
    )
    vram_pass = bool(torch_vram_pass and gpu_total_vram_pass)
    validation_status = validation_report["status"] if validation_report is not None else None
    if not vram_pass:
        status = "R4_VALIDATION_FAIL" if validation_report is not None else "R4_TRAIN_FAIL"
    elif validation_report is None:
        status = "R4_TRAIN_PASS"
    elif validation_status == "EVAL_PASS":
        status = "R4_VALIDATION_PASS"
    else:
        status = "R4_VALIDATION_PARTIAL"
    result = {
        "status": status,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": args.mode,
        "device": device_name,
        "seed": args.seed,
        "updates": args.updates,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "view_side": args.view_side,
        "spacing_um": args.spacing_um,
        "standardization": args.standardization,
        "native_stos_no_checkpoint": True,
        "split_report": split_report,
        "training_seconds": round(train_seconds, 3),
        "peak_vram_allocated_gb": round(peak_alloc, 3),
        "peak_vram_reserved_gb": round(peak_reserved, 3),
        "gpu_total_used_peak_gb": round(peak_gpu_gb, 3),
        "vram_limit_gb": VRAM_GATE_GB,
        "torch_vram_pass": torch_vram_pass,
        "gpu_total_vram_pass": gpu_total_vram_pass,
        "vram_pass": vram_pass,
        "url_spacing_um_verified": float(url_spacing_um),
        "resumed_from": resume_loaded_from,
        "updates_jsonl": str(jsonl_path),
        "updates_records": records,
        "remote_stats": get_remote_stats(),
        "checkpoints": checkpoint_paths,
        "validation_eval": (
            {
                "status": validation_status,
                "metrics": validation_report["metrics"],
                "block_bootstrap": validation_report["block_bootstrap"],
                "tiles_evaluated": validation_report["tiles_evaluated"],
                "tiles_total": validation_report["tiles_total"],
                "path": str(run_dir / "validation_eval.json"),
            }
            if validation_report is not None
            else None
        ),
    }
    (run_dir / "r4_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "metrics": str(run_dir / "r4_metrics.json")}, indent=2))
    complete = bool(
        vram_pass
        and (validation_report is None or validation_report["status"] == "EVAL_PASS")
    )
    return 0 if complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
