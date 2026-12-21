#!/usr/bin/env python3
"""Export compact inference-only EMA teacher weights from an R4 checkpoint.

The source checkpoint contains student, teacher and optimizer states (~391 MB).
This script writes only the EMA teacher state dict plus clean model settings and
provenance metadata, yielding a file below 100 MiB for public release assets.

R4.0 (2,000 updates, view 96) and R4.2 (8,000 updates, view 128) checkpoints are
supported; mode, update and view_side are read from the checkpoint.  No training
data, labels, coordinates or local paths are copied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch

FORMAT = "r4-teacher-weights-v1"
MODEL_SETTING_KEYS = (
    "net",
    "widths",
    "blocks",
    "stem",
    "norm",
    "field_width",
    "field_stride",
    "attention",
    "standardization",
    "ink_head",
    "view_side",
)
MAX_FILE_BYTES = 100 * 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_settings(raw: dict[str, Any]) -> dict[str, Any]:
    missing = [key for key in MODEL_SETTING_KEYS if key not in raw]
    if missing:
        raise ValueError(f"checkpoint settings missing keys: {missing}")
    clean: dict[str, Any] = {}
    for key in MODEL_SETTING_KEYS:
        value = raw[key]
        if isinstance(value, tuple):
            value = list(value)
        clean[key] = value
    return clean


def _infer_model_version(update: int, view_side: int) -> str:
    if update == 2000 and view_side == 96:
        return "r4.0"
    if update == 8000 and view_side == 128:
        return "r4.2"
    raise ValueError(
        f"cannot infer model version from update={update}, view_side={view_side}; "
        "pass --model-version explicitly"
    )


def export_one(
    checkpoint_path: Path,
    out_path: Path,
    *,
    expected_seed: int | None = None,
    expected_update: int | None = None,
    model_version: str | None = None,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    out_path = Path(out_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    source_sha = sha256_file(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint payload is not a dict")
    mode = str(payload.get("mode", ""))
    if mode not in {"r4.0", "r4.1"}:
        raise ValueError(f"unexpected data mode {mode!r}")
    update = int(payload.get("update", -1))
    if update < 1:
        raise ValueError(f"unexpected update {payload.get('update')!r}")
    if expected_update is not None and update != int(expected_update):
        raise ValueError(f"update mismatch: checkpoint={update}, expected={expected_update}")
    seed = int(payload.get("seed", -1))
    if expected_seed is not None and seed != int(expected_seed):
        raise ValueError(f"seed mismatch: checkpoint={seed}, expected={expected_seed}")
    view_side = int(payload.get("view_side", 0))
    settings = clean_settings(payload["settings"])
    if int(settings.get("view_side", -1)) != view_side:
        raise ValueError("settings.view_side differs from checkpoint view_side")
    detected_version = _infer_model_version(update, view_side)
    version = model_version or detected_version
    if version != detected_version:
        raise ValueError(
            f"model version mismatch: checkpoint looks like {detected_version}, got {version}"
        )
    teacher = payload.get("teacher")
    if not isinstance(teacher, dict) or not teacher:
        raise ValueError("checkpoint has no teacher state dict")
    if "student" not in payload or "optimizer" not in payload:
        raise ValueError("unexpected checkpoint format (student/optimizer missing)")
    clean_teacher: dict[str, torch.Tensor] = {}
    n_params = 0
    for key, value in teacher.items():
        if not torch.is_tensor(value):
            raise ValueError(f"teacher entry {key!r} is not a tensor")
        if value.dtype != torch.float32:
            raise ValueError(f"teacher entry {key!r} dtype {value.dtype} != float32")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"teacher entry {key!r} contains non-finite values")
        tensor = value.detach().to("cpu").contiguous().clone()
        clean_teacher[str(key)] = tensor
        n_params += int(tensor.numel())

    validation_metrics: dict[str, Any] | None = None
    evaluation_path = checkpoint_path.parent / "validation_eval.json"
    if evaluation_path.is_file():
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        if evaluation.get("partition") == "validation" and evaluation.get("scroll") == "PHerc1667":
            metrics = evaluation.get("metrics") or {}
            validation_metrics = {
                "average_precision": metrics.get("average_precision"),
                "best_f0_5": metrics.get("best_f0_5"),
                "f0_5_at_0_5": metrics.get("f0_5_at_0_5"),
                "best_f0_5_threshold": metrics.get("best_f0_5_threshold"),
                "partition": "validation",
                "scroll": "PHerc1667",
                "holdout_evaluated": False,
            }

    metadata: dict[str, Any] = {
        "schema": FORMAT,
        "exported_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_checkpoint_filename": checkpoint_path.name,
        "source_checkpoint_sha256": source_sha,
        "mode": mode,
        "model_version": version,
        "seed": seed,
        "update": update,
        "weights": "teacher",
        "weights_kind": "EMA teacher",
        "n_parameters": int(n_params),
        "n_state_tensors": int(len(clean_teacher)),
        "spacing_um": float(payload.get("spacing_um", 2.399)),
        "standardization": str(payload.get("standardization", "view")),
        "view_side": view_side,
        "learning_rate": float(payload.get("learning_rate", 3e-4)),
        "batch_size": int(payload.get("batch_size", 4)),
        "ema_momentum": float(payload.get("ema_momentum", 0.994)),
        "validation_metrics": validation_metrics,
        "pherc0139_evaluated": False,
        "holdout_evaluated": False,
        "paris4_accessed": False,
        "license_note": (
            "Released under MIT (see LICENSE), following public Vesuvius "
            "Challenge model release practice. Underlying Vesuvius Challenge "
            "CT data are not included and remain CC BY-NC 4.0. "
            "See THIRD_PARTY_NOTICES.md."
        ),
    }
    exported: dict[str, Any] = {
        "format": FORMAT,
        "settings": settings,
        "teacher": clean_teacher,
        "metadata": metadata,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(out_path.name + ".partial")
    torch.save(exported, partial)
    size = partial.stat().st_size
    if size >= MAX_FILE_BYTES:
        partial.unlink(missing_ok=True)
        raise RuntimeError(f"exported file {size} bytes exceeds 100 MiB limit")
    partial.replace(out_path)
    out_sha = sha256_file(out_path)
    return {
        "model_version": version,
        "seed": seed,
        "update": update,
        "view_side": view_side,
        "out_path": str(out_path),
        "bytes": int(size),
        "sha256": out_sha,
        "n_parameters": int(n_params),
        "n_state_tensors": int(len(clean_teacher)),
        "source_checkpoint_filename": checkpoint_path.name,
        "source_checkpoint_sha256": source_sha,
        "status": "EXPORTED",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export compact R4 EMA teacher weights.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--expected-update", type=int, default=None)
    parser.add_argument("--model-version", choices=("r4.0", "r4.2"), default=None)
    args = parser.parse_args(argv)
    result = export_one(
        args.checkpoint,
        args.out,
        expected_seed=args.seed,
        expected_update=args.expected_update,
        model_version=args.model_version,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
