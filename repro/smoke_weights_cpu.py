#!/usr/bin/env python3
"""CPU-only smoke test for released R4.0 and R4.2 weights.

Checks every exported checkpoint:
- SHA-256 and format/settings metadata;
- strict load through the vendored treat-as-official `load_checkpoint`;
- deterministic synthetic 3D forward pass (view 96^3 for R4.0, 128^3 for R4.2);
- optional bitwise comparison against the original full checkpoints when
  ``--source-r4-0-root`` / ``--source-r4-2-root`` point to private training results.

No CT volume, label file, GPU or holdout is used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

RELEASE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RELEASE_ROOT / "code" / "vendor"))
sys.path.insert(0, str(RELEASE_ROOT / "code" / "experiments" / "island1"))

import torch  # noqa: E402

from vesuvius.ink_detection.stos.model import load_checkpoint  # noqa: E402

SPACING_UM = 2.399
MODEL_SPECS = (
    {"model_version": "r4.0", "seeds": (13, 27, 42), "side": 96, "update": 2000},
    {"model_version": "r4.2", "seeds": (13, 27, 42), "side": 128, "update": 8000},
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def synthetic_batch(side: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(13)
    ct = torch.randn((1, side, side, side), generator=generator, dtype=torch.float32)
    valid = torch.ones((1, side, side, side), dtype=torch.bool)
    valid[:, :8, :7, :6] = False
    spacing = torch.tensor([SPACING_UM], dtype=torch.float32)
    return ct, valid, spacing


def forward_summary(model: torch.nn.Module, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> dict[str, Any]:
    ct, valid, spacing = batch
    started = time.perf_counter()
    with torch.inference_mode():
        field = model(ct, valid, spacing)
    elapsed = time.perf_counter() - started
    finite = bool(torch.isfinite(field).all())
    return {
        "output_shape": [int(v) for v in field.shape],
        "output_dtype": str(field.dtype),
        "n_outputs": int(field.numel()),
        "all_finite": finite,
        "mean": float(field.float().mean()),
        "std": float(field.float().std()),
        "forward_seconds_cpu": round(float(elapsed), 3),
        "output": field,
    }


def state_dicts_equal(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> tuple[bool, int, float]:
    if set(left) != set(right):
        return False, max(len(left), len(right)), float("inf")
    max_abs = 0.0
    for key in sorted(left):
        a = left[key]
        b = right[key]
        if a.shape != b.shape or a.dtype != b.dtype:
            return False, len(left), float("inf")
        if not torch.equal(a, b):
            diff = float((a.float() - b.float()).abs().max()) if a.numel() else 0.0
            return False, len(left), diff
        if a.numel():
            max_abs = max(max_abs, float((a.float() - b.float()).abs().max()))
    return True, len(left), max_abs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify released R4.0/R4.2 weights on CPU (no data).")
    parser.add_argument("--weights-dir", type=Path, default=RELEASE_ROOT / "weights")
    parser.add_argument("--model-version", choices=("r4.0", "r4.2"), default=None)
    parser.add_argument("--source-r4-0-root", type=Path, default=None)
    parser.add_argument("--source-r4-2-root", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    weights_dir = args.weights_dir.expanduser().resolve()
    source_roots = {
        "r4.0": args.source_r4_0_root.expanduser().resolve() if args.source_r4_0_root else None,
        "r4.2": args.source_r4_2_root.expanduser().resolve() if args.source_r4_2_root else None,
    }
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    checked_models: list[str] = []
    for spec in MODEL_SPECS:
        model_version = str(spec["model_version"])
        if args.model_version is not None and args.model_version != model_version:
            continue
        checked_models.append(model_version)
        side = int(spec["side"])
        expected_update = int(spec["update"])
        batch = synthetic_batch(side)
        source_root = source_roots[model_version]
        for seed in spec["seeds"]:
            path = weights_dir / f"{model_version.replace('.', '_')}_seed{seed}_teacher.pt"
            record: dict[str, Any] = {"model_version": model_version, "seed": seed, "file": path.name}
            try:
                if not path.is_file():
                    raise FileNotFoundError(path)
                digest = sha256_file(path)
                model, payload = load_checkpoint(path, weights="teacher", device="cpu")
                model.eval()
                metadata = payload.get("metadata") or {}
                if payload.get("format") != "r4-teacher-weights-v1":
                    raise ValueError(f"unexpected format {payload.get('format')!r}")
                if metadata.get("model_version", "r4.0") != model_version:
                    raise ValueError("model_version metadata mismatch")
                if metadata.get("seed") != seed or metadata.get("update") != expected_update:
                    raise ValueError("seed/update metadata mismatch")
                if payload.get("settings", {}).get("view_side") != side:
                    raise ValueError(f"view_side != {side}")
                out = forward_summary(model, batch)
                output = out.pop("output")
                if not out["all_finite"]:
                    raise ValueError("non-finite forward output")
                record.update({
                    "sha256": digest,
                    "bytes": int(path.stat().st_size),
                    "n_parameters": int(sum(p.numel() for p in model.parameters())),
                    "n_state_tensors": len(payload["teacher"]),
                    "settings": payload["settings"],
                    "metadata": metadata,
                    "forward": out,
                })
                if source_root is not None:
                    source_path = source_root / f"seed_{seed}" / f"checkpoint-{expected_update}.pt"
                    if not source_path.is_file():
                        raise FileNotFoundError(source_path)
                    source_sha = sha256_file(source_path)
                    if source_sha != metadata.get("source_checkpoint_sha256"):
                        raise ValueError("source checkpoint hash does not match export metadata")
                    source_payload = torch.load(source_path, map_location="cpu", weights_only=False)
                    equal, n_tensors, max_abs = state_dicts_equal(payload["teacher"], source_payload["teacher"])
                    record["source_checkpoint_sha256"] = source_sha
                    record["source_state_dict_equal"] = bool(equal)
                    record["source_state_dict_tensors"] = int(n_tensors)
                    record["source_state_dict_max_abs_diff"] = float(max_abs)
                    if not equal:
                        raise ValueError("exported teacher state dict differs from source checkpoint")
                    if seed == 13:
                        source_model, _ = load_checkpoint(source_path, weights="teacher", device="cpu")
                        source_model.eval()
                        source_out = forward_summary(source_model, batch)
                        source_field = source_out.pop("output")
                        max_forward_diff = float((output - source_field).abs().max())
                        record["source_forward_seed13_max_abs_diff"] = max_forward_diff
                        record["source_forward_seed13_allclose_1e-6"] = bool(
                            torch.allclose(output, source_field, rtol=0.0, atol=1e-6)
                        )
                        record["source_forward_max_abs_diff"] = max_forward_diff
                        record["source_forward_allclose_1e-6"] = bool(
                            torch.allclose(output, source_field, rtol=0.0, atol=1e-6)
                        )
                        if max_forward_diff != 0.0:
                            raise ValueError(f"forward output differs by {max_forward_diff}")
                record["status"] = "PASS"
            except Exception as exc:  # noqa: BLE001
                record["status"] = "FAIL"
                record["error"] = repr(exc)
                errors.append(f"{model_version} seed {seed}: {exc!r}")
            records.append(record)

    report: dict[str, Any] = {
        "schema": "r4-weights-verification-v1",
        "status": "WEIGHTS_VERIFICATION_PASS" if not errors else "WEIGHTS_VERIFICATION_FAIL",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": "cpu",
        },
        "models_checked": checked_models,
        "synthetic_input": {
            "generator_seed": 13,
            "spacing_um": SPACING_UM,
            "invalid_padding_spelled": "ct[:, :8, :7, :6] marked invalid",
            "real_data_used": False,
            "building_block_shapes": {v: [1, int(s["side"]), int(s["side"]), int(s["side"])] for v, s in ((str(x["model_version"]), x) for x in MODEL_SPECS)},
        },
        "source_equivalence_checked": any(root is not None for root in source_roots.values()),
        "source_equivalence_checked_by_model": {k: v is not None for k, v in source_roots.items()},
        "seeds": records,
        "errors": errors,
        "pherc0139_evaluated": False,
        "holdout_evaluated": False,
    }
    payload_text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.out is not None:
        out_path = args.out.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload_text, encoding="utf-8", newline="\n")
    print(payload_text) if args.out is None else print(json.dumps({
        "status": report["status"],
        "out": str(args.out),
        "models_checked": checked_models,
        "weights": {f"{r['model_version']}_seed{r['seed']}": r["status"] for r in records},
        "errors": errors,
    }, indent=2))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
