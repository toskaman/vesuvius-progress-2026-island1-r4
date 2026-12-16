#!/usr/bin/env python3
"""Reproducible single-tile qualitative example on PHerc1667 validation.

This script reads ONLY the frozen PHerc1667 validation partition. It never opens
PHerc0139 holdout data and never accesses PHerc. Paris. 4 data.

What is safe to publish:
- an aggregate-only JSON summary (counts, metrics, mean probabilities, binned
  histogram counts) with no raw CT, labels, coordinates, per-point scores or
  per-tile prediction maps.

What must stay local-only and unpublished:
- the optional SVG panel written with ``--out-panel``. It shows one CT slice,
  labeled points on that slice and the predicted probability slice. The script
  refuses to write this panel inside the public release package; write it to a
  path outside the repository and do not redistribute it.

Deterministic selection rule (v1):
Among PHerc1667 validation patch-128 tiles with at least 30 positive and 30
negative labeled points, select the tile whose total labeled point count is
closest to the median of that candidate set; tie-break lexicographically by the
tile key. The tile key/bbox are not written to the JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "code" / "vendor", ROOT / "code" / "experiments" / "island1"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

EXPECTED_PATCH_SIDE = 128
EXPECTED_WEIGHTS_SHA256 = "562e52b0857ccdcc7b3adc5ad24d1afbce1dcb46eb537633aa8be00e00579873"
EXPECTED_SPACING_UM = 2.399
EXPECTED_VIEW_SIDE = 96
EXPECTED_VALIDATION_POINTS = 158385
EXPECTED_VALIDATION_POSITIVE = 63249
MIN_PER_CLASS = 30
SELECTION_RULE = "mixed_label_tile_min_30_per_class_median_total_v1"
VALUE_BINS = 10


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reject_forbidden_source(text: str, label: str) -> None:
    low = text.lower().replace(" ", "").replace(".", "").replace("_", "").replace("-", "")
    if "pherc0139" in low or "paris4" in low or "phercparis4" in low:
        raise RuntimeError(f"{label} refers to forbidden holdout/Paris4 data: {text!r}")


def select_example_tile(
    points_zyx,
    labels,
    *,
    patch_side: int = EXPECTED_PATCH_SIDE,
    min_per_class: int = MIN_PER_CLASS,
) -> tuple[int, Any, int, int]:
    import numpy as np

    voxel = np.floor(np.asarray(points_zyx)).astype(np.int64)
    keys = (voxel // int(patch_side)).astype(np.int64)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    totals = np.bincount(inverse, minlength=len(unique_keys)).astype(np.int64)
    positives = np.bincount(
        inverse, weights=np.asarray(labels, dtype=np.float64), minlength=len(unique_keys)
    ).astype(np.int64)
    candidates = [
        i
        for i in range(len(unique_keys))
        if int(positives[i]) >= int(min_per_class)
        and int(totals[i] - positives[i]) >= int(min_per_class)
    ]
    if not candidates:
        raise RuntimeError(
            f"no mixed-label validation tile with >= {min_per_class} points per class"
        )
    median_total = float(np.median([int(totals[i]) for i in candidates]))
    # Tie-break on the lexicographic tile key so the choice is deterministic.
    chosen = min(
        candidates,
        key=lambda i: (
            abs(int(totals[i]) - median_total),
            tuple(int(v) for v in unique_keys[i]),
        ),
    )
    return chosen, unique_keys[chosen], int(totals[chosen]), int(positives[chosen])


def histogram_by_class(scores, labels) -> dict[str, Any]:
    import numpy as np

    edges = [round(i / VALUE_BINS, 4) for i in range(VALUE_BINS + 1)]
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.uint8)
    pos_hist, _ = np.histogram(s[y == 1], bins=VALUE_BINS, range=(0.0, 1.0))
    neg_hist, _ = np.histogram(s[y == 0], bins=VALUE_BINS, range=(0.0, 1.0))
    if int(pos_hist.sum()) != int(y.sum()) or int(neg_hist.sum()) != int(len(y) - y.sum()):
        raise RuntimeError("histogram counts do not sum to class counts")
    return {
        "bin_edges": edges,
        "positive_counts": [int(v) for v in pos_hist],
        "negative_counts": [int(v) for v in neg_hist],
    }


def _svg_escape(text: Any) -> str:
    import html

    return html.escape(str(text), quote=True)


def _color_map(value: float) -> str:
    """Small blue -> light -> red approximation for local-only probability slices."""
    v = max(0.0, min(1.0, float(value)))
    if v < 0.5:
        t = v / 0.5
        r = int(30 + t * 225)
        g = int(60 + t * 170)
        b = int(150 + t * 50)
    else:
        t = (v - 0.5) / 0.5
        r = int(255 - t * 35)
        g = int(230 - t * 190)
        b = int(200 - t * 150)
    return f"#{r:02x}{g:02x}{b:02x}"


def write_local_panel(
    path: Path,
    *,
    raw_zyx,
    prob_dhw,
    local_voxel_zyx,
    labels,
    metrics: dict[str, Any],
    counts: dict[str, int],
    selection_note: str,
) -> None:
    """Write a local-only 3-panel SVG: CT slice, labeled points, prediction slice."""
    import numpy as np

    raw = np.asarray(raw_zyx)
    prob = np.asarray(prob_dhw, dtype=np.float32)
    vox = np.asarray(local_voxel_zyx, dtype=np.int64)
    y = np.asarray(labels, dtype=np.uint8)
    if raw.shape != prob.shape or raw.ndim != 3:
        raise RuntimeError(f"unexpected panel array shapes raw={raw.shape} prob={prob.shape}")
    # Pick the slice with the most labeled points; ties use the lower z index.
    z_counts = np.bincount(vox[:, 0], minlength=raw.shape[0])
    z = int(np.argmax(z_counts))
    # Local-only display uses a 64 x 64 downsample of the 128 x 128 slice.
    factor = 2
    side = raw.shape[1] // factor
    if side != raw.shape[2] // factor or raw.shape[1] % factor or raw.shape[2] % factor:
        raise RuntimeError("panel slice is not divisible by 2")

    def downsample(arr2d) -> np.ndarray:
        return arr2d.reshape(side, factor, side, factor).mean(axis=(1, 3))

    ct2d = downsample(raw[z].astype(np.float32))
    lo, hi = np.percentile(ct2d, [1.0, 99.0])
    if not math.isfinite(float(hi - lo)) or hi <= lo:
        lo, hi = float(ct2d.min()), float(max(1.0, ct2d.max()))
    ct_norm = np.clip((ct2d - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    pr2d = downsample(prob[z].astype(np.float32))

    px, py = 36, 100
    cell = 4  # 64 px per panel at 2x display scale; 16 px spacing
    panel_w = side * cell
    panel_gap = 44
    w = 2 * px + 3 * panel_w + 2 * panel_gap
    h = 555
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="Local-only PHerc1667 validation tile example">',
        '<title>LOCAL-ONLY PHerc1667 validation tile example</title>',
        '<rect x="0" y="0" width="100%" height="100%" fill="#0b1220"/>',
        '<style>text{font-family:Segoe UI,Arial,sans-serif;fill:#e5e7eb}.t{font-size:18px;font-weight:700}.s{font-size:12px;fill:#cbd5e1}.warn{font-size:12px;fill:#fca5a5;font-weight:700}.cap{font-size:12px;fill:#e5e7eb}</style>',
        '<text x="24" y="30" class="t">LOCAL-ONLY qualitative panel — PHerc1667 internal validation (seed 13 teacher)</text>',
        '<text x="24" y="50" class="warn">DO NOT REDISTRIBUTE: contains a derived CT slice, label points and prediction slice. Not in the public package.</text>',
        f'<text x="24" y="68" class="s">{_svg_escape(selection_note)}</text>',
    ]
    titles = ["(a) CT slice (uint8, p1-p99)", "(b) labeled points near slice", "(c) predicted ink probability"]
    for pi, title in enumerate(titles):
        x0 = px + pi * (panel_w + panel_gap)
        parts.append(f'<text x="{x0}" y="{py - 10}" class="cap">{_svg_escape(title)}</text>')
        if pi == 0:
            for yy in range(side):
                for xx in range(side):
                    v = float(ct_norm[yy, xx])
                    c = int(round(20 + v * 220))
                    parts.append(
                        f'<rect x="{x0 + xx * cell}" y="{py + yy * cell}" width="{cell}" height="{cell}" fill="#{c:02x}{c:02x}{c:02x}"/>'
                    )
        elif pi == 2:
            for yy in range(side):
                for xx in range(side):
                    parts.append(
                        f'<rect x="{x0 + xx * cell}" y="{py + yy * cell}" width="{cell}" height="{cell}" fill="{_color_map(float(pr2d[yy, xx]))}"/>'
                    )
        else:
            parts.append(
                f'<rect x="{x0}" y="{py}" width="{panel_w}" height="{panel_w}" fill="#111827"/>'
            )
            # Points within +/- 1 voxel in z so the display has a small readable sample.
            near = np.flatnonzero(np.abs(vox[:, 0] - z) <= 1)
            for idx in near:
                _, yy, xx = (int(v) for v in vox[int(idx)])
                cx = x0 + int(xx // factor) * cell + cell / 2
                cy = py + int(yy // factor) * cell + cell / 2
                color = "#22c55e" if int(y[int(idx)]) == 1 else "#f97316"
                parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="2.4" fill="{color}" opacity="0.9"/>')

    stats_y = py + panel_w + 46
    parts.append(f'<text x="24" y="{stats_y}" class="cap">Tile z-slice {z} (local index) · points ±1 voxel shown · tile counts: {counts["points_scored"]} labeled points ({counts["positive_points"]} ink / {counts["negative_points"]} background)</text>')
    parts.append(f'<text x="24" y="{stats_y + 20}" class="cap">Single-tile metrics: AP {float(metrics["average_precision"]):.4f} · F0.5@0.5 {float(metrics["f0_5_at_0_5"]):.4f} · best F0.5 {float(metrics["best_f0_5"]):.4f} at threshold {float(metrics["best_f0_5_threshold"]):.4f}</text>')
    parts.append(f'<text x="24" y="{stats_y + 40}" class="warn">Illustrative single tile only — not holdout, not cross-scroll, not a readable-text claim, not a performance estimate.</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Single-tile qualitative example on PHerc1667 validation (aggregate public JSON + optional local-only panel)."
    )
    parser.add_argument("--split-json", type=Path, required=True, help="Frozen split JSON with verified SHA-256")
    parser.add_argument("--labels", type=Path, required=True, help="Frozen source labels Parquet with verified SHA-256")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "r4_0_seed13_teacher.pt")
    parser.add_argument("--volume-url", default=None, help="Public PHerc1667 Zarr URL (default: results/r4_0_config.json)")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Optional cache directory (default: system temp)")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for torch (ignored for CUDA)")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--out-json", type=Path, required=True, help="Aggregate-only JSON path (safe to publish)")
    parser.add_argument("--out-panel", type=Path, default=None, help="LOCAL-ONLY panel SVG path outside the public package")
    args = parser.parse_args(argv)

    if args.batch_size < 1 or args.threads < 1:
        raise SystemExit("--batch-size and --threads must be positive")

    # The frozen split filename legitimately mentions both partitions; split_guard
    # verifies its hashes and load_partition_samples("validation", ...) below only
    # touches the PHerc1667 validation partition.
    out_json = args.out_json.expanduser().resolve()
    out_panel = args.out_panel.expanduser().resolve() if args.out_panel is not None else None
    if out_panel is not None:
        try:
            out_panel.relative_to(ROOT.resolve())
        except ValueError:
            pass
        else:
            raise SystemExit("--out-panel must be outside the public package (local-only derived data)")
        reject_forbidden_source(str(out_panel), "--out-panel")

    config = json.loads((ROOT / "results" / "r4_0_config.json").read_text(encoding="utf-8"))
    volume_url = args.volume_url or str(config["data_policy"]["public_volume_url"])
    reject_forbidden_source(volume_url, "--volume-url")
    if volume_url != str(config["data_policy"]["public_volume_url"]):
        raise SystemExit("--volume-url must match the public PHerc1667 URL recorded in results/r4_0_config.json")

    import numpy as np
    import torch

    import split_guard
    from r4_eval import (
        average_precision,
        best_f_beta,
        f_beta_at_threshold,
        load_partition_samples,
    )
    from vesuvius.ink_detection.stos.infer import infer_bbox
    from vesuvius.ink_detection.stos.model import load_checkpoint
    from vesuvius.ink_detection.volume_io import CroppedVolumeView, open_volume

    if args.device == "cpu":
        torch.set_num_threads(int(args.threads))
    elif not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    torch_device = torch.device(args.device)
    if not args.weights.is_file():
        raise SystemExit(f"missing weights: {args.weights}")
    weights_sha = sha256_file(args.weights)
    if weights_sha != EXPECTED_WEIGHTS_SHA256:
        raise SystemExit(
            "--weights must be the released v1.0.0/v1.0.1 seed-13 teacher export "
            f"r4_0_seed13_teacher.pt (SHA-256 {EXPECTED_WEIGHTS_SHA256}); got {weights_sha}"
        )

    split = split_guard.load_split(args.split_json, labels_path=args.labels, verify_hashes=True)
    points, labels = load_partition_samples(
        "validation", args.split_json, args.labels, split=split
    )
    if len(points) != EXPECTED_VALIDATION_POINTS or int(labels.sum()) != EXPECTED_VALIDATION_POSITIVE:
        raise RuntimeError(
            f"unexpected validation counts: points={len(points)} positives={int(labels.sum())}"
        )
    voxel = np.floor(points).astype(np.int64)
    tile_i, tile_key, total_points, positive_points = select_example_tile(points, labels)
    idx = np.flatnonzero(
        ((voxel // EXPECTED_PATCH_SIDE).astype(np.int64) == tile_key).all(axis=1)
    )
    if len(idx) != total_points:
        raise RuntimeError(f"tile selection mismatch: {len(idx)} != {total_points}")
    model, _ = load_checkpoint(args.weights, weights="teacher", device=torch_device)
    model.eval()
    if int(model.config.view_side) != EXPECTED_VIEW_SIDE:
        raise RuntimeError(f"unexpected model view_side {model.config.view_side}")
    step = int(model.config.view_side // 2)

    volume = open_volume(volume_url, 0, cache_dir=args.cache_dir, cache_max_gb=50.0)
    try:
        shape = np.asarray(volume.shape, dtype=np.int64)
        origin = np.minimum(tile_key * EXPECTED_PATCH_SIDE, shape - EXPECTED_PATCH_SIDE)
        origin = np.maximum(origin, 0)
        local_voxel = voxel[idx] - origin
        if ((local_voxel < 0) | (local_voxel >= EXPECTED_PATCH_SIDE)).any():
            raise RuntimeError("tile crop does not contain all assigned labeled points")
        bbox = (
            int(origin[0]), int(origin[1]), int(origin[2]),
            int(origin[0] + EXPECTED_PATCH_SIDE),
            int(origin[1] + EXPECTED_PATCH_SIDE),
            int(origin[2] + EXPECTED_PATCH_SIDE),
        )
        crop_view = CroppedVolumeView(volume, bbox)
        t0 = time.perf_counter()
        volume.prefetch_bbox(bbox)
        with torch.inference_mode():
            prob_dhw = infer_bbox(
                model,
                crop_view,
                (0, 0, 0, EXPECTED_PATCH_SIDE, EXPECTED_PATCH_SIDE, EXPECTED_PATCH_SIDE),
                batch_size=int(args.batch_size),
                step=step,
                device=torch_device,
                use_autocast=(torch_device.type == "cuda"),
                output_stride=1,
                spacing_um=EXPECTED_SPACING_UM,
            )
        elapsed = time.perf_counter() - t0
        probs = prob_dhw[
            local_voxel[:, 0], local_voxel[:, 1], local_voxel[:, 2]
        ].astype(np.float32)
        if not np.isfinite(probs).all():
            raise RuntimeError("non-finite predictions on example tile")
        if len(probs) != total_points:
            raise RuntimeError("prediction count mismatch")
        y_true = labels[idx].astype(np.uint8)
        ap = float(average_precision(y_true, probs))
        best_f, best_threshold = best_f_beta(y_true, probs, beta=0.5)
        fixed_f = float(f_beta_at_threshold(y_true, probs, 0.5, beta=0.5))
        if not all(math.isfinite(v) for v in (ap, best_f, best_threshold, fixed_f)):
            raise RuntimeError("non-finite example metrics")
        hist = histogram_by_class(probs, y_true)
        metrics = {
            "average_precision": ap,
            "best_f0_5": float(best_f),
            "best_f0_5_threshold": float(best_threshold),
            "f0_5_at_0_5": fixed_f,
        }
        counts = {
            "tiles_evaluated": 1,
            "points_scored": int(len(y_true)),
            "positive_points": int(y_true.sum()),
            "negative_points": int(len(y_true) - int(y_true.sum())),
        }
        result: dict[str, Any] = {
            "schema": "r4-0-qualitative-example-public-v1",
            "status": "QUALITATIVE_EXAMPLE_DONE",
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "scope": "single deterministic tile from PHerc1667 internal validation; illustrative only",
            "selection_rule": SELECTION_RULE,
            "selection_rule_description": (
                "Among PHerc1667 validation patch-128 tiles with at least 30 positive and at least "
                "30 negative labeled points, select the tile whose total labeled point count is "
                "closest to the median total of that candidate set; tie-break lexicographically by "
                "tile key. The tile key and bbox are not published."
            ),
            "seed": 13,
            "weights": {
                "file": "r4_0_seed13_teacher.pt",
                "format": "r4-teacher-weights-v1",
                "sha256": weights_sha,
                "weights": "teacher",
            },
            "inference": {
                "partition": "validation",
                "scroll": "PHerc1667",
                "seed_only": True,
                "device": args.device,
                "threads": int(args.threads) if args.device == "cpu" else None,
                "patch_side_vox": EXPECTED_PATCH_SIDE,
                "patch_side_mm": 0.307072,
                "spacing_um": EXPECTED_SPACING_UM,
                "model_view_side": EXPECTED_VIEW_SIDE,
                "strict_crop_view": "CroppedVolumeView",
                "seconds": round(float(elapsed), 3),
                "all_predictions_finite": True,
            },
            "tile_counts": counts,
            "metrics": metrics,
            "predicted_probability_summary": {
                "positive_mean": float(probs[y_true == 1].mean()),
                "negative_mean": float(probs[y_true == 0].mean()),
                "positive_median": float(np.median(probs[y_true == 1])),
                "negative_median": float(np.median(probs[y_true == 0])),
            },
            "probability_histogram": hist,
            "caveat": (
                "SINGLE TILE, ILLUSTRATIVE ONLY: deterministic mixed-label validation tile, not "
                "chosen for a favorable outcome; not a performance estimate, not holdout, not "
                "cross-scroll, and not a readable-text claim."
            ),
            "public_redistribution": {
                "raw_ct_scans": False,
                "labels": False,
                "label_coordinates": False,
                "per_point_scores": False,
                "per_tile_prediction_maps": False,
                "ct_or_prediction_images_in_package": False,
            },
            "governance": {
                "partition": "validation",
                "scroll": "PHerc1667",
                "pherc0139_evaluated": False,
                "holdout_evaluated": False,
                "paris4_accessed": False,
            },
            "reproduce": {
                "script": "repro/qualitative_example.py",
                "command": (
                    "python repro/qualitative_example.py --split-json <frozen_split.json> "
                    "--labels <frozen_labels.parquet> --weights weights/r4_0_seed13_teacher.pt "
                    "--device cpu --out-json <local>/qualitative_example.json"
                ),
                "panel_note": (
                    "Optional --out-panel writes a LOCAL-ONLY CT/label/prediction SVG outside the "
                    "package; never redistribute that panel."
                ),
            },
        }
        out_json.parent.mkdir(parents=True, exist_ok=True)
        tmp_json = out_json.with_name(out_json.name + ".tmp")
        tmp_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        tmp_json.replace(out_json)
        if out_panel is not None:
            raw_crop = np.zeros((EXPECTED_PATCH_SIDE,) * 3, dtype=volume.dtype)
            crop_view.read_bbox_into((0, 0, 0, EXPECTED_PATCH_SIDE, EXPECTED_PATCH_SIDE, EXPECTED_PATCH_SIDE), raw_crop)
            write_local_panel(
                out_panel,
                raw_zyx=raw_crop,
                prob_dhw=prob_dhw,
                local_voxel_zyx=local_voxel,
                labels=y_true,
                metrics=metrics,
                counts=counts,
                selection_note=(
                    f"Deterministic rule: {SELECTION_RULE}; {total_points} labeled points "
                    f"({positive_points} ink / {total_points - positive_points} background)."
                ),
            )
        print(json.dumps({
            "status": result["status"],
            "out_json": str(out_json),
            "out_panel": str(out_panel) if out_panel is not None else None,
            "tile_counts": counts,
            "metrics": {k: round(float(v), 6) for k, v in metrics.items()},
            "predicted_probability_summary": {
                k: round(float(v), 6) for k, v in result["predicted_probability_summary"].items()
            },
            "pherc0139_evaluated": False,
            "paris4_accessed": False,
        }, indent=2))
        return 0
    finally:
        close = getattr(volume, "close", None)
        if callable(close):
            close()


if __name__ == "__main__":
    raise SystemExit(main())
