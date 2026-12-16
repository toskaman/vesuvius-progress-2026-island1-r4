#!/usr/bin/env python3
"""One-time CPU-only derivation of a PHerc1667-only labels Parquet.

The shared source labels file contains several scrolls in one row group. This
script streams it in small batches, keeps only rows with scroll == PHerc1667,
writes a small-row-group Parquet, verifies the result, and records hashes and
counts in a sidecar JSON. It never opens a volume, never evaluates any model,
and never calls eval_pherc0139.py. After this derivation, R4.1 training and the
memory probe read only the PHerc1667-only file.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path("G:/Papyrus")
SOURCE = ROOT / "data/cycle4/derived/stos_ink_labels.non_paris4.parquet"
OUT = ROOT / "data/cycle4/derived/stos_ink_labels.pherc1667_only.parquet"
META = ROOT / "data/cycle4/derived/stos_ink_labels.pherc1667_only.meta.json"
EXPECTED_SOURCE_SHA256 = "098b0d98e6b652981e8cdae2795c5b75bc110f7a241aed88d0797204790b4a35"
SCROLL = "PHerc1667"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    started = time.time()
    source_sha = sha256_file(SOURCE)
    if source_sha != EXPECTED_SOURCE_SHA256:
        raise RuntimeError(f"source labels sha256 mismatch: {source_sha}")
    pf = pq.ParquetFile(SOURCE, memory_map=True, pre_buffer=False)
    schema = pf.schema_arrow
    columns = list(schema.names)
    if "scroll" not in columns or "points_zyx" not in columns:
        raise RuntimeError("source labels schema missing scroll/points_zyx")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    meta_tmp = META.with_name(META.name + ".tmp")
    rows = 0
    points = 0
    labels: dict[str, int] = {}
    seen_ids: set[str] = set()
    writer = pq.ParquetWriter(tmp, schema, compression="snappy")
    try:
        for batch in pf.iter_batches(batch_size=16, columns=columns, use_threads=False):
            mask = pc.equal(batch.column("scroll"), SCROLL)
            selected = batch.filter(mask)
            if selected.num_rows == 0:
                continue
            scrolls_b = [str(v) for v in pc.unique(selected.column("scroll")).to_pylist()]
            if scrolls_b != [SCROLL]:
                raise RuntimeError(f"unexpected scrolls after filter: {scrolls_b}")
            rows += selected.num_rows
            points += int(pc.sum(pc.list_value_length(selected.column("points_zyx"))).as_py() or 0)
            for name in selected.column("label").to_pylist():
                key = str(name)
                labels[key] = labels.get(key, 0) + 1
            seen_ids.update(str(v) for v in selected.column("scribble_id").to_pylist())
            writer.write_batch(selected)
    finally:
        writer.close()
    os.replace(tmp, OUT)

    out_pf = pq.ParquetFile(OUT, memory_map=True, pre_buffer=False)
    out_rows = int(out_pf.metadata.num_rows)
    out_scrolls = sorted(
        str(v) for v in pc.unique(out_pf.read(columns=["scroll"]).column("scroll")).to_pylist()
    )
    if out_rows != rows or out_scrolls != [SCROLL]:
        raise RuntimeError(f"derived verification failed rows={out_rows}/{rows} scrolls={out_scrolls}")
    derived_sha = sha256_file(OUT)
    meta: dict[str, Any] = {
        "schema": "pherc1667-labels-derived-v1",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_path": str(SOURCE),
        "source_sha256": source_sha,
        "derived_path": str(OUT),
        "derived_sha256": derived_sha,
        "scrolls": out_scrolls,
        "rows": rows,
        "points": points,
        "unique_ids": len(seen_ids),
        "labels": dict(sorted(labels.items())),
        "row_groups": int(out_pf.metadata.num_row_groups),
        "pherc0139_rows_included": 0,
        "volume_opened": False,
        "model_evaluated": False,
        "elapsed_seconds": round(time.time() - started, 3),
    }
    meta_tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(meta_tmp, META)
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
