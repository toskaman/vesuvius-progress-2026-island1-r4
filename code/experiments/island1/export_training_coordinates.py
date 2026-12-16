#!/usr/bin/env python3
"""Export exact PHerc1667 R4.0 training coordinates and split provenance.

R4.0 trains on PHerc1667 seed rows only (5081 rows / 3045 scribble IDs). This
script reads the frozen split JSON, manifest and label parquet (PHerc1667,
grown=False only) and writes per-row bboxes for those 5081 rows, plus the
validation blocks excluded from training. It never opens a CT volume and never
reads PHerc0139 rows into the output. Optional R4.1 grown rows are summarized
only (not used by R4.0; 6076 rows / ~103.6M points).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path("G:/Papyrus/vesuvius-autonomous-swarm-v5")
SPLIT_PATH = ROOT / "state/CYCLE_4_SPLIT_PHERC1667_TO_PHERC0139.json"
MANIFEST_PATH = ROOT / "state/CYCLE_4_DATA_MANIFEST.json"
LABELS_PATH = Path("G:/Papyrus/data/cycle4/derived/stos_ink_labels.non_paris4.parquet")
DEFAULT_OUT = Path("G:/Papyrus/wt-island1/experiments/island1/training_coordinates.json")
EXPECTED_SPLIT_SHA256 = "5cc98c0de7af76fcb113c55344efd0d8273d3af345ecf56e1a9bb782e866ca3f"
EXPECTED_LABELS_SHA256 = "098b0d98e6b652981e8cdae2795c5b75bc110f7a241aed88d0797204790b4a35"
EXPECTED_MANIFEST_SHA256 = "3bcef01fa4c710de7931899ee02ba81d29cfd8df17ca815af63138cf0799f51a"
VOLUME_URL = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hash_ids(ids: list[str]) -> str:
    text = "\n".join(sorted(str(v) for v in ids)) + "\n"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def summarize_partition(spec: dict[str, Any], label: str) -> dict[str, Any]:
    summary = dict(spec["summary"])
    ids = [str(v) for v in spec.get("scribble_ids", [])]
    return {
        "label": label,
        "rows": int(summary["rows"]),
        "points": int(summary["points"]),
        "unique_ids": int(summary["unique_ids"]),
        "seed_rows": int(summary.get("seed_rows", 0)),
        "grown_rows": int(summary.get("grown_rows", 0)),
        "unique_seed_ids": int(summary.get("unique_seed_ids", 0)),
        "unique_grown_ids": int(summary.get("unique_grown_ids", 0)),
        "row_labels": summary.get("row_labels", {}),
        "grown_rows_by_label": summary.get("grown_rows_by_label", {}),
        "bbox_zyx_float": summary.get("bbox_zyx"),
        "id_list_count": len(ids),
        "id_list_sha256": hash_ids(ids) if ids else None,
    }


def exact_seed_rows(labels_path: Path, train_seed_ids: set[str], summary: dict[str, Any]) -> list[dict[str, Any]]:
    # Filter to PHerc1667 grown=False labels before touching points; PHerc0139 is excluded by the filter.
    table = pq.read_table(
        labels_path,
        columns=["scroll", "scribble_id", "label", "grown", "points_zyx"],
        filters=[("scroll", "=", "PHerc1667"), ("grown", "=", False)],
    )
    scrolls = sorted(str(v) for v in pc.unique(table["scroll"]).to_pylist())
    if scrolls != ["PHerc1667"]:
        raise RuntimeError(f"unexpected scrolls after filter: {scrolls}")
    if bool(pc.any(table["grown"]).as_py()):
        raise RuntimeError("grown=True row passed the seed-only filter")
    ids_col = table["scribble_id"]
    mask = pc.is_in(ids_col, value_set=pc.cast(sorted(train_seed_ids), ids_col.type))
    selected = table.filter(mask)
    rows: list[dict[str, Any]] = []
    total_points = 0
    label_counts: dict[str, int] = {}
    union_min = np.full(3, np.inf, dtype=np.float64)
    union_max = np.full(3, -np.inf, dtype=np.float64)
    for row in selected.to_pylist():
        sid = str(row["scribble_id"])
        if sid not in train_seed_ids:
            raise RuntimeError(f"non-train seed row leaked: {sid}")
        pts_raw = row["points_zyx"]
        if not pts_raw:
            raise RuntimeError(f"empty points_zyx for {sid}")
        pts = np.asarray(pts_raw, dtype=np.float64).reshape(-1, 3)
        if not np.isfinite(pts).all():
            raise RuntimeError(f"non-finite coordinates for {sid}")
        lo = pts.min(axis=0)
        hi = pts.max(axis=0)
        union_min = np.minimum(union_min, lo)
        union_max = np.maximum(union_max, hi)
        label = str(row["label"])
        label_counts[label] = label_counts.get(label, 0) + 1
        total_points += len(pts)
        rows.append({
            "scribble_id": sid,
            "label": label,
            "grown": False,
            "n_points": int(len(pts)),
            "bbox_zyx": [
                round(float(lo[0]), 4), round(float(lo[1]), 4), round(float(lo[2]), 4),
                round(float(hi[0]), 4), round(float(hi[1]), 4), round(float(hi[2]), 4),
            ],
        })
    rows.sort(key=lambda r: (r["scribble_id"], r["label"]))
    table = selected = None
    if len(rows) != int(summary["rows"]):
        raise RuntimeError(f"seed row count {len(rows)} != summary {summary['rows']}")
    if total_points != int(summary["points"]):
        raise RuntimeError(f"seed point count {total_points} != summary {summary['points']}")
    if label_counts != summary.get("row_labels"):
        raise RuntimeError(f"seed label counts {label_counts} != summary {summary.get('row_labels')}")
    expected_bbox = summary.get("bbox_zyx")
    if expected_bbox is not None:
        actual_bbox = [float(union_min[0]), float(union_min[1]), float(union_min[2]), float(union_max[0]), float(union_max[1]), float(union_max[2])]
        if not all(math.isclose(a, b, rel_tol=0.0, abs_tol=1e-3) for a, b in zip(actual_bbox, expected_bbox)):
            raise RuntimeError(f"seed union bbox {actual_bbox} != summary bbox {expected_bbox}")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--labels", type=Path, default=LABELS_PATH)
    args = parser.parse_args(argv)

    split_sha = sha256_file(args.split)
    labels_sha = sha256_file(args.labels)
    manifest_sha = sha256_file(args.manifest)
    if split_sha != EXPECTED_SPLIT_SHA256:
        raise SystemExit(f"split SHA-256 mismatch: {split_sha}")
    if labels_sha != EXPECTED_LABELS_SHA256:
        raise SystemExit(f"labels SHA-256 mismatch: {labels_sha}")
    if manifest_sha != EXPECTED_MANIFEST_SHA256:
        raise SystemExit(f"manifest SHA-256 mismatch: {manifest_sha}")

    split = json.loads(args.split.read_text(encoding="utf-8"))
    if split.get("frozen") is not True or split.get("zero_paris4_policy") != "STRICT":
        raise SystemExit("split is not frozen with strict zero-Paris4 policy")
    parts = split["partitions"]
    train = parts["train"]
    seed = train["seed"]
    grown = train["grown"]
    val = parts["validation"]

    seed_ids = {str(v) for v in seed["scribble_ids"]}
    grown_ids = {str(v) for v in grown["scribble_ids"]}
    val_ids = {str(v) for v in val["scribble_ids"]}
    holdout_ids = {str(v) for v in parts["holdout_test"]["scribble_ids"]}
    if seed_ids & grown_ids or (seed_ids | grown_ids) & val_ids or (seed_ids | grown_ids | val_ids) & holdout_ids:
        raise SystemExit("overlap detected between frozen partitions")
    ph1667_role = str(split.get("scroll_roles", {}).get("PHerc1667", {}).get("role", ""))
    if not ph1667_role.startswith("primary_train_val"):
        raise SystemExit(f"unexpected PHerc1667 role: {ph1667_role!r}")
    if split.get("source_filtered_stos", {}).get("paris4_rows") != 0:
        raise SystemExit("source declares Paris4 rows")

    seed_rows = exact_seed_rows(args.labels, seed_ids, seed["summary"])
    rows_payload = json.dumps(seed_rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
    rows_sha = hashlib.sha256(rows_payload).hexdigest()

    seed_summary = summarize_partition(seed, "train_seed")
    seed_summary.update({
        "per_row_coordinates_embedded": True,
        "per_row_coordinate_count": len(seed_rows),
        "per_row_coordinate_sha256": rows_sha,
        "exact_r4_0_training_rows": seed_rows,
    })
    grown_summary = summarize_partition(grown, "train_grown")
    grown_summary.update({
        "per_row_coordinates_embedded": False,
        "note": "Optional R4.1 only; NOT used by R4.0. Aggregate bbox/hash provided; 103.6M points not embedded.",
    })

    out = {
        "schema": "vesuvius-training-coordinates-v2",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": "Exact R4.0 PHerc1667 seed-only training coordinates and split provenance",
        "scroll": "PHerc1667",
        "volume": {
            "url": VOLUME_URL,
            "resolution_level": 0,
            "spacing_um": 2.399,
            "read_mode": "remote S3 streaming with local chunk cache; no full-volume local copy",
        },
        "zero_paris4_policy": "STRICT",
        "pherc0139_used_for_training": False,
        "pherc0139_used_for_validation": False,
        "pherc0139_holdout_evaluated": False,
        "normalization_r4_0": {
            "spacing_um": 2.399,
            "standardization": "view",
            "scope": "intra-crop view standardization at train and inference; no global scroll mean/std fitted",
            "segmentation_at_inference": False,
            "global_fit_roles": None,
        },
        "training": {
            "r4_0_seed_only": seed_summary,
            "r4_1_grown_optional_not_used_by_r4_0": grown_summary,
            "all_r4_1_train": {
                "rows": int(train["summary"]["rows"]),
                "points": int(train["summary"]["points"]),
                "unique_ids": int(train["summary"]["unique_ids"]),
                "bbox_zyx": train["summary"].get("bbox_zyx"),
                "note": "R4.0 uses only r4_0_seed_only; R4.1 would add train_grown.",
            },
        },
        "held_out_from_training": {
            "internal_validation": {
                "partition": "validation",
                "scroll": "PHerc1667",
                "seed_only": True,
                "rows": int(val["summary"]["rows"]),
                "points": int(val["summary"]["points"]),
                "unique_ids": int(val["summary"]["unique_ids"]),
                "bbox_zyx": val["summary"].get("bbox_zyx"),
                "val_block_count": int(val.get("val_block_count", len(val.get("val_blocks", [])))),
                "val_blocks": val.get("val_blocks", []),
                "block_size_voxels_per_axis": split["parameters"]["block_size_voxels_per_axis"],
                "block_size_mm": split["parameters"]["block_size_mm"],
                "safety_margin_voxels": split["parameters"]["safety_margin_voxels"],
                "role": val.get("role"),
            },
            "holdout_test": {
                "scroll": "PHerc0139",
                "role": parts["holdout_test"].get("role"),
                "unique_seed_ids": int(parts["holdout_test"]["summary"]["unique_ids"]),
                "evaluated": False,
                "note": "Never loaded by train_r4_3d.py; separate HITL gate required.",
            },
        },
        "split": {
            "path": str(args.split),
            "sha256": split_sha,
            "split_core_sha256": split.get("split_core_sha256"),
            "assignment_sha256": split.get("assignment_sha256"),
            "frozen_at_utc": split.get("frozen_at_utc"),
            "parameters": split["parameters"],
            "split_normalization_policy_reference_only": split.get("normalization_policy"),
        },
        "labels": {
            "path": str(args.labels),
            "sha256": labels_sha,
            "paris4_rows": 0,
        },
        "manifest": {
            "path": str(args.manifest),
            "sha256": manifest_sha,
        },
    }
    out_path = args.out.expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "status": "TRAINING_COORDINATES_OK",
        "schema": out["schema"],
        "out": str(out_path),
        "train_seed_rows_embedded": len(seed_rows),
        "train_seed_points": seed_summary["points"],
        "row_coordinates_sha256": rows_sha,
        "grown_rows_optional_summary_only": grown_summary["rows"],
        "val_blocks": out["held_out_from_training"]["internal_validation"]["val_block_count"],
        "holdout_evaluated": False,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
