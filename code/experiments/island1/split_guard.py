#!/usr/bin/env python3
"""Frozen Cycle 4 split verifier and strict partition builders.

Every train/val/eval script must load its labels through this module. It checks
SHA-256 fingerprints, frozen state, partition counts, disjointness, and the zero
PHerc0139 / zero PHercParis4 rules before any model or volume is touched.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path("G:/Papyrus")
SPLIT_PATH = ROOT / "vesuvius-autonomous-swarm-v5/state/CYCLE_4_SPLIT_PHERC1667_TO_PHERC0139.json"
MANIFEST_PATH = ROOT / "vesuvius-autonomous-swarm-v5/state/CYCLE_4_DATA_MANIFEST.json"
LABELS_PATH = ROOT / "data/cycle4/derived/stos_ink_labels.non_paris4.parquet"
PHERC1667_LABELS_PATH = ROOT / "data/cycle4/derived/stos_ink_labels.pherc1667_only.parquet"
PHERC1667_LABELS_META_PATH = ROOT / "data/cycle4/derived/stos_ink_labels.pherc1667_only.meta.json"
EXPECTED_SPLIT_SHA256 = "5cc98c0de7af76fcb113c55344efd0d8273d3af345ecf56e1a9bb782e866ca3f"
EXPECTED_SPLIT_CORE_SHA256 = "5e055c9a1b9342a14f63fbbefd13fb5a4c96d16bd66b0e5ddbe1b19a7b3af748"
EXPECTED_LABELS_SHA256 = "098b0d98e6b652981e8cdae2795c5b75bc110f7a241aed88d0797204790b4a35"
EXPECTED_PHERC1667_LABELS_SHA256 = "388329f10a2607f3582b36129022e09dcee4bab776401d5e5aa40d62b83bcb4c"
EXPECTED_PHERC1667_LABELS_ROWS = 15126
EXPECTED_PHERC1667_LABELS_POINTS = 146564442
FORBIDDEN_SCROLLS = {"PHercParis4", "PHerc0139"}
TRAIN_VAL_SCROLL = "PHerc1667"
HOLDOUT_SCROLL = "PHerc0139"


def sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verify_sha256(path: Path, expected: str, label: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"{label} SHA-256 mismatch: got {actual}, expected {expected}")
    return actual


def verify_pherc1667_labels(
    path: str | Path = PHERC1667_LABELS_PATH,
    *,
    meta_path: str | Path = PHERC1667_LABELS_META_PATH,
) -> dict[str, Any]:
    """Verify the PHerc1667-only derived labels file and its sidecar metadata."""
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(f"PHerc1667-only labels parquet missing: {path}")
    actual = verify_sha256(path, EXPECTED_PHERC1667_LABELS_SHA256, "PHerc1667-only labels parquet")
    meta_path = Path(meta_path)
    meta: dict[str, Any] | None = None
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        checks = {
            "schema": meta.get("schema") == "pherc1667-labels-derived-v1",
            "source_sha256": meta.get("source_sha256") == EXPECTED_LABELS_SHA256,
            "derived_sha256": meta.get("derived_sha256") == EXPECTED_PHERC1667_LABELS_SHA256,
            "scrolls": meta.get("scrolls") == [TRAIN_VAL_SCROLL],
            "rows": int(meta.get("rows", -1)) == EXPECTED_PHERC1667_LABELS_ROWS,
            "points": int(meta.get("points", -1)) == EXPECTED_PHERC1667_LABELS_POINTS,
            "pherc0139_rows_included": meta.get("pherc0139_rows_included") == 0,
        }
        if not all(checks.values()):
            raise RuntimeError(f"PHerc1667-only labels metadata mismatch: {checks}")
    pf = pq.ParquetFile(path, memory_map=True, pre_buffer=False)
    rows = int(pf.metadata.num_rows)
    if rows != EXPECTED_PHERC1667_LABELS_ROWS:
        raise RuntimeError(f"PHerc1667-only labels rows={rows} != {EXPECTED_PHERC1667_LABELS_ROWS}")
    scrolls = sorted(str(v) for v in pc.unique(pf.read(columns=["scroll"]).column("scroll")).to_pylist())
    if scrolls != [TRAIN_VAL_SCROLL]:
        raise RuntimeError(f"PHerc1667-only labels scrolls={scrolls}, expected [{TRAIN_VAL_SCROLL}]")
    return {
        "path": str(path),
        "sha256": actual,
        "rows": rows,
        "points": EXPECTED_PHERC1667_LABELS_POINTS,
        "scrolls": scrolls,
        "meta_ok": meta is not None,
    }


def _resolve_read_labels_path(labels_path: Path, partition: str) -> tuple[Path, dict[str, Any] | None]:
    """Use the PHerc1667-only derived file for PHerc1667 partitions; holdout/custom paths stay unchanged."""
    if partition != "holdout" and labels_path.resolve() == LABELS_PATH.resolve():
        info = verify_pherc1667_labels()
        return PHERC1667_LABELS_PATH, info
    return labels_path, None


def load_split(
    split_path: str | Path = SPLIT_PATH,
    *,
    labels_path: str | Path = LABELS_PATH,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    split_path = Path(split_path)
    if verify_hashes:
        verify_sha256(split_path, EXPECTED_SPLIT_SHA256, "split JSON")
        verify_sha256(Path(labels_path), EXPECTED_LABELS_SHA256, "labels parquet")
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if split.get("frozen") is not True or split.get("status") != "FROZEN_PRE_TRAINING":
        raise RuntimeError(f"split is not frozen pre-training: status={split.get('status')!r} frozen={split.get('frozen')!r}")
    if split.get("zero_paris4_policy") != "STRICT":
        raise RuntimeError(f"zero Paris4 policy is not STRICT: {split.get('zero_paris4_policy')!r}")
    if split.get("split_core_sha256") != EXPECTED_SPLIT_CORE_SHA256:
        raise RuntimeError(f"split_core_sha256 mismatch: {split.get('split_core_sha256')!r}")
    manifest_rel = str(split["manifest_path"])
    manifest_path = split_path.parent.parent / manifest_rel
    if not manifest_path.is_file():
        manifest_path = ROOT / "vesuvius-autonomous-swarm-v5" / manifest_rel
    if verify_hashes:
        verify_sha256(manifest_path, str(split["manifest_sha256"]), "manifest JSON")
    source = split.get("source_filtered_stos", {})
    if source.get("paris4_rows") != 0:
        raise RuntimeError(f"source_filtered_stos declares paris4_rows={source.get('paris4_rows')!r}")
    if verify_hashes and source.get("sha256") != EXPECTED_LABELS_SHA256:
        raise RuntimeError(f"source_filtered_stos sha256 mismatch: {source.get('sha256')!r}")
    partitions = split["partitions"]
    train_seed_ids = set(partitions["train"]["seed"]["scribble_ids"])
    train_grown_ids = set(partitions["train"]["grown"]["scribble_ids"])
    val_ids = set(partitions["validation"]["scribble_ids"])
    holdout_ids = set(partitions["holdout_test"]["scribble_ids"])
    all_sets = (train_seed_ids, train_grown_ids, val_ids, holdout_ids)
    if sum(len(s) for s in all_sets) != len(set().union(*all_sets)):
        raise RuntimeError("train_seed/train_grown/validation/holdout scribble IDs overlap")
    if not all(all_sets):
        raise RuntimeError("one or more frozen partitions are empty")
    constants = {
        "train_seed": (partitions["train"]["seed"]["summary"], train_seed_ids, TRAIN_VAL_SCROLL, False),
        "train_grown": (partitions["train"]["grown"]["summary"], train_grown_ids, TRAIN_VAL_SCROLL, True),
        "validation": (partitions["validation"]["summary"], val_ids, TRAIN_VAL_SCROLL, False),
        "holdout": (partitions["holdout_test"]["summary"], holdout_ids, HOLDOUT_SCROLL, False),
    }
    for name, (summary, ids, scroll, grown) in constants.items():
        if int(summary["rows"]) <= 0 or int(summary["points"]) <= 0:
            raise RuntimeError(f"{name}: empty split summary")
        if int(summary["unique_ids"]) != len(ids):
            raise RuntimeError(f"{name}: unique_ids={summary['unique_ids']} does not match ID list length {len(ids)}")
        if int(summary["seed_rows"] if not grown else summary["grown_rows"]) != int(summary["rows"]):
            raise RuntimeError(f"{name}: summary seed/grown row flag mismatch")
        if scroll == TRAIN_VAL_SCROLL and grown:
            if any(str(v).startswith("scribble:") for v in ids):
                raise RuntimeError(f"{name}: grown partition contains seed IDs")
        if name in {"train_seed", "train_grown", "validation"} and scroll in FORBIDDEN_SCROLLS:
            raise RuntimeError(f"{name}: forbidden scroll {scroll}")
    return split


def partition_spec(split: dict[str, Any], partition: str) -> tuple[set[str], str, bool, dict[str, Any]]:
    parts = split["partitions"]
    if partition == "train_seed":
        spec = parts["train"]["seed"]
        return set(spec["scribble_ids"]), TRAIN_VAL_SCROLL, False, spec["summary"]
    if partition == "train_grown":
        spec = parts["train"]["grown"]
        return set(spec["scribble_ids"]), TRAIN_VAL_SCROLL, True, spec["summary"]
    if partition == "validation":
        spec = parts["validation"]
        return set(spec["scribble_ids"]), TRAIN_VAL_SCROLL, False, spec["summary"]
    if partition == "holdout":
        spec = parts["holdout_test"]
        return set(spec["scribble_ids"]), HOLDOUT_SCROLL, False, spec["summary"]
    raise ValueError(f"unknown partition {partition!r}")


def _iter_selected_batches(
    labels_path: Path,
    *,
    scroll: str,
    grown_expected: bool,
    ids: set[str],
    columns: list[str],
    batch_size: int,
):
    """Yield selected RecordBatches without materializing the whole Parquet row group."""
    parquet_file = pq.ParquetFile(labels_path, memory_map=True, pre_buffer=False)
    schema = parquet_file.schema_arrow
    id_array = pa.array(sorted(ids), type=schema.field("scribble_id").type)
    for batch in parquet_file.iter_batches(
        batch_size=batch_size, columns=columns, use_threads=False
    ):
        mask = pc.and_(
            pc.and_(
                pc.equal(batch.column("scroll"), scroll),
                pc.equal(batch.column("grown"), grown_expected),
            ),
            pc.is_in(batch.column("scribble_id"), value_set=id_array),
        )
        selected = batch.filter(mask)
        if selected.num_rows == 0:
            continue
        yield selected


def build_partition_table(
    partition: str,
    split_path: str | Path = SPLIT_PATH,
    labels_path: str | Path = LABELS_PATH,
    *,
    split: dict[str, Any] | None = None,
) -> pa.Table:
    """Return the exact frozen partition table after strict assertions (streamed read)."""
    labels_path = Path(labels_path)
    if split is None:
        split = load_split(split_path, labels_path=labels_path, verify_hashes=True)
    else:
        # A caller-supplied split object must never bypass the label-source hash.
        verify_sha256(labels_path, EXPECTED_LABELS_SHA256, "labels parquet")
    ids, scroll, grown_expected, summary = partition_spec(split, partition)
    if partition != "holdout" and scroll in FORBIDDEN_SCROLLS:
        raise RuntimeError(f"{partition}: forbidden scroll {scroll} for train/val")
    if partition == "holdout" and scroll != HOLDOUT_SCROLL:
        raise RuntimeError(f"holdout must be {HOLDOUT_SCROLL}, got {scroll}")
    read_labels_path, derived_info = _resolve_read_labels_path(labels_path, partition)
    schema = pq.ParquetFile(read_labels_path, memory_map=True, pre_buffer=False).schema_arrow
    columns = list(schema.names)
    selected_batches: list[pa.RecordBatch] = []
    for selected_batch in _iter_selected_batches(
        read_labels_path,
        scroll=scroll,
        grown_expected=grown_expected,
        ids=ids,
        columns=columns,
        batch_size=64,
    ):
        scrolls_b = [str(v) for v in pc.unique(selected_batch.column("scroll")).to_pylist()]
        if scrolls_b != [scroll]:
            raise RuntimeError(f"{partition}: unexpected scrolls {scrolls_b}, expected [{scroll}]")
        if scroll == "PHercParis4" or "PHercParis4" in scrolls_b:
            raise RuntimeError(f"{partition}: PHercParis4 is strictly forbidden")
        grown_values_b = {bool(v) for v in pc.unique(selected_batch.column("grown")).to_pylist()}
        if grown_values_b != {bool(grown_expected)}:
            raise RuntimeError(f"{partition}: grown flags {grown_values_b} != {{{grown_expected}}}")
        selected_batches.append(selected_batch)
    if not selected_batches:
        raise RuntimeError(f"{partition}: empty partition after scribble_id filter")
    selected = pa.Table.from_batches(selected_batches, schema=schema)
    del selected_batches
    scrolls = [str(v) for v in pc.unique(selected["scroll"]).to_pylist()]
    if scrolls != [scroll]:
        raise RuntimeError(f"{partition}: unexpected scrolls {scrolls}, expected [{scroll}]")
    if scroll == "PHercParis4" or "PHercParis4" in scrolls:
        raise RuntimeError(f"{partition}: PHercParis4 is strictly forbidden")
    grown_values = set(bool(v) for v in pc.unique(selected["grown"]).to_pylist())
    if grown_values != {bool(grown_expected)}:
        raise RuntimeError(f"{partition}: grown flags {grown_values} != {{{grown_expected}}}")
    selected_ids = {str(v) for v in pc.unique(selected["scribble_id"]).to_pylist()}
    if not selected_ids <= ids:
        raise RuntimeError(f"{partition}: filtered IDs are not a subset of frozen IDs")
    if len(selected_ids) != len(ids):
        missing = sorted(ids - selected_ids)[:5]
        raise RuntimeError(f"{partition}: missing frozen IDs ({len(ids - selected_ids)}), e.g. {missing}")
    rows = selected.num_rows
    points = int(pc.sum(pc.list_value_length(selected["points_zyx"])).as_py() or 0)
    if rows != int(summary["rows"]):
        raise RuntimeError(f"{partition}: rows={rows} != frozen summary rows={summary['rows']}")
    if points != int(summary["points"]):
        raise RuntimeError(f"{partition}: points={points} != frozen summary points={summary['points']}")
    if len(selected_ids) != int(summary["unique_ids"]):
        raise RuntimeError(f"{partition}: unique IDs={len(selected_ids)} != frozen summary={summary['unique_ids']}")
    if partition in {"train_seed", "train_grown", "validation"}:
        if "PHerc0139" in scrolls or "PHercParis4" in scrolls:
            raise RuntimeError(f"{partition}: forbidden holdout/Paris4 scroll present")
    return selected


def write_training_parquet_streamed(
    mode: str,
    split_path: str | Path,
    labels_path: str | Path,
    train_path: str | Path,
    val_path: str | Path,
    *,
    split: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """R4.1 only: stream seed then grown train rows and validation into small row groups."""
    if mode != "r4.1":
        raise ValueError(f"streamed writer is only for r4.1, got {mode!r}")
    labels_path = Path(labels_path)
    if split is None:
        split = load_split(split_path, labels_path=labels_path, verify_hashes=True)
    else:
        verify_sha256(labels_path, EXPECTED_LABELS_SHA256, "labels parquet")
    train_path = Path(train_path)
    val_path = Path(val_path)
    train_path.parent.mkdir(parents=True, exist_ok=True)
    val_path.parent.mkdir(parents=True, exist_ok=True)
    read_labels_path, derived_info = _resolve_read_labels_path(labels_path, "train")
    schema = pq.ParquetFile(read_labels_path, memory_map=True, pre_buffer=False).schema_arrow
    columns = list(schema.names)
    train_tmp = train_path.with_name(train_path.name + ".tmp")
    val_tmp = val_path.with_name(val_path.name + ".tmp")

    def _write_partition(partition: str, writer: Any, *, batch_size: int) -> dict[str, Any]:
        ids, scroll, grown_expected, summary = partition_spec(split, partition)
        if scroll != TRAIN_VAL_SCROLL or scroll in FORBIDDEN_SCROLLS:
            raise RuntimeError(f"{partition}: unsafe scroll {scroll}")
        rows = 0
        points = 0
        seen_ids: set[str] = set()
        labels: dict[str, int] = {}
        for selected in _iter_selected_batches(
            read_labels_path,
            scroll=scroll,
            grown_expected=grown_expected,
            ids=ids,
            columns=columns,
            batch_size=batch_size,
        ):
            scrolls_b = [str(v) for v in pc.unique(selected.column("scroll")).to_pylist()]
            if scrolls_b != [scroll] or "PHercParis4" in scrolls_b or "PHerc0139" in scrolls_b:
                raise RuntimeError(f"{partition}: unsafe scrolls {scrolls_b}")
            grown_values_b = {bool(v) for v in pc.unique(selected.column("grown")).to_pylist()}
            if grown_values_b != {bool(grown_expected)}:
                raise RuntimeError(f"{partition}: grown flags {grown_values_b} != {{{grown_expected}}}")
            rows += selected.num_rows
            points += int(pc.sum(pc.list_value_length(selected.column("points_zyx"))).as_py() or 0)
            seen_ids.update(str(v) for v in selected.column("scribble_id").to_pylist())
            if "label" in columns:
                for name in selected.column("label").to_pylist():
                    key = str(name)
                    labels[key] = labels.get(key, 0) + 1
            writer.write_batch(selected)
        if rows != int(summary["rows"]):
            raise RuntimeError(f"{partition}: rows={rows} != frozen summary rows={summary['rows']}")
        if points != int(summary["points"]):
            raise RuntimeError(f"{partition}: points={points} != frozen summary points={summary['points']}")
        if len(seen_ids) != int(summary["unique_ids"]):
            raise RuntimeError(f"{partition}: unique IDs={len(seen_ids)} != frozen summary={summary['unique_ids']}")
        if not seen_ids <= ids or len(seen_ids) != len(ids):
            raise RuntimeError(f"{partition}: streamed scribble IDs do not match frozen IDs")
        expected_labels = summary.get("row_labels")
        if isinstance(expected_labels, dict) and dict(sorted(labels.items())) != dict(sorted(expected_labels.items())):
            raise RuntimeError(f"{partition}: streamed label counts {labels} != {expected_labels}")
        return {
            "rows": rows,
            "points": points,
            "unique_ids": len(seen_ids),
            "labels": dict(sorted(labels.items())),
            "scrolls": [scroll],
        }

    try:
        train_writer = pq.ParquetWriter(train_tmp, schema, compression="snappy")
        try:
            train_seed_info = _write_partition("train_seed", train_writer, batch_size=64)
            train_grown_info = _write_partition("train_grown", train_writer, batch_size=32)
        finally:
            train_writer.close()
        val_writer = pq.ParquetWriter(val_tmp, schema, compression="snappy")
        try:
            val_info = _write_partition("validation", val_writer, batch_size=64)
        finally:
            val_writer.close()
        os.replace(train_tmp, train_path)
        os.replace(val_tmp, val_path)
    except BaseException:
        for tmp in (train_tmp, val_tmp):
            try:
                tmp.unlink()
            except OSError:
                pass
        raise
    train_info = {
        "rows": train_seed_info["rows"] + train_grown_info["rows"],
        "points": train_seed_info["points"] + train_grown_info["points"],
        "unique_ids": train_seed_info["unique_ids"] + train_grown_info["unique_ids"],
        "scrolls": [TRAIN_VAL_SCROLL],
        "seed": train_seed_info,
        "grown": train_grown_info,
    }
    return {
        "mode": mode,
        "train": train_info,
        "validation": val_info,
        "train_parquet": str(train_path),
        "validation_parquet": str(val_path),
        "streamed_row_groups": True,
        "read_labels_path": str(read_labels_path),
        "pherc1667_labels_sha256": derived_info["sha256"] if derived_info else None,
        "source_labels_sha256": EXPECTED_LABELS_SHA256,
    }


def build_training_tables(
    mode: str,
    split_path: str | Path = SPLIT_PATH,
    labels_path: str | Path = LABELS_PATH,
    *,
    split: dict[str, Any] | None = None,
) -> tuple[pa.Table, pa.Table]:
    if mode == "r4.1":
        raise ValueError("r4.1 must use write_training_parquet_streamed (memory-safe path)")
    if mode != "r4.0":
        raise ValueError(f"mode must be r4.0, got {mode!r}")
    if split is None:
        split = load_split(split_path, labels_path=labels_path, verify_hashes=True)
    train_seed = build_partition_table("train_seed", split_path, labels_path, split=split)
    val = build_partition_table("validation", split_path, labels_path, split=split)
    return train_seed, val
