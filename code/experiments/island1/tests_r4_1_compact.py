#!/usr/bin/env python3
"""CPU-only regression tests for streamed/compact R4.1 label loading.

No CT volume is opened, no GPU is used, and PHerc0139 is never evaluated.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import split_guard
from vesuvius.ink_detection.stos import data as stos_data


def test_drop_overlap_equivalence() -> None:
    rng = np.random.default_rng(7)
    exist = np.rint(rng.uniform(0, 50, size=(500, 3))).astype(np.float32)
    cand = np.rint(rng.uniform(0, 50, size=(900, 3))).astype(np.float32)
    exist_i = np.rint(exist).astype(np.int64)
    cand_i = np.rint(cand).astype(np.int64)
    exist_keys = (exist_i[:, 0] << 40) | (exist_i[:, 1] << 20) | exist_i[:, 2]
    cand_keys = (cand_i[:, 0] << 40) | (cand_i[:, 1] << 20) | cand_i[:, 2]
    expected = ~np.isin(cand_keys, np.unique(exist_keys))
    got = stos_data._drop_overlapping_voxels(cand, exist)
    assert np.array_equal(got, expected)


def test_partition_tables_streamed_counts() -> None:
    split = split_guard.load_split(verify_hashes=True)
    seed = split_guard.build_partition_table(
        "train_seed", split=split, labels_path=split_guard.LABELS_PATH
    )
    assert seed.num_rows == 5081
    assert sorted(str(v) for v in seed["scroll"].unique().to_pylist()) == ["PHerc1667"]
    val = split_guard.build_partition_table(
        "validation", split=split, labels_path=split_guard.LABELS_PATH
    )
    assert val.num_rows == 1119
    del seed, val


def test_compact_vs_default_on_small_real_parquet() -> None:
    split = split_guard.load_split(verify_hashes=True)
    seed = split_guard.build_partition_table(
        "train_seed", split=split, labels_path=split_guard.LABELS_PATH
    )
    positives = seed.filter(pc.equal(seed["label"], "ink")).slice(0, 80)
    negatives = seed.filter(pc.not_equal(seed["label"], "ink")).slice(0, 80)
    small = pa.concat_tables([positives, negatives])
    del seed, positives, negatives
    with tempfile.TemporaryDirectory(prefix="stos_compact_test_") as td:
        path = Path(td) / "small_seed.parquet"
        pq.write_table(small, path, compression="snappy", row_group_size=32)
        old = stos_data.load_labels(
            path, scroll="PHerc1667", tube_radius=1.0, compact_cells=False
        )
        new = stos_data.load_labels(
            path, scroll="PHerc1667", tube_radius=1.0, compact_cells=True
        )
        assert old.points_zyx_N3.shape == new.points_zyx_N3.shape
        assert np.array_equal(old.points_zyx_N3, new.points_zyx_N3)
        assert np.array_equal(old.ink_N, new.ink_N)
        assert np.array_equal(old.scribble_N, new.scribble_N)
        assert np.array_equal(old.category_N, new.category_N)
        assert np.array_equal(old.grown_N, new.grown_N)
        assert np.array_equal(old.anchor_categories_C, new.anchor_categories_C)
        assert np.allclose(old.anchor_cat_probs_C, new.anchor_cat_probs_C)

        rng = np.random.default_rng(11)
        for _ in range(25):
            center = new.points_zyx_N3[rng.integers(0, len(new.points_zyx_N3))]
            low = center - rng.uniform(0, 200, size=3)
            high = center + rng.uniform(0, 200, size=3)
            a = np.sort(stos_data.query_cells_in_box(old, low, high))
            b = np.sort(stos_data.query_cells_in_box(new, low, high))
            assert np.array_equal(a, b)

        keys = np.floor(new.points_zyx_N3 / stos_data.CELL_SIZE).astype(np.int64)
        uniq = np.unique(keys, axis=0)
        for cell in uniq[:30]:
            key = (int(cell[0]), int(cell[1]), int(cell[2]))
            d = old.cells.get(key)
            q = new.cells.get(key)
            assert d is not None and q is not None
            assert np.array_equal(d, q)
        assert new.cells.get((-1, 0, 0)) is None


def test_near_segment_chunking_equivalence() -> None:
    import torch

    a = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    b = torch.tensor([101.0, 101.0, 101.0], dtype=torch.float64)
    chunked = stos_data._near_segment(a, b, 1.0)
    full = stos_data._filter_box_voxels(a, b, [-1, -1, -1], [102, 102, 102], 1.0)
    assert len(chunked) > 0 and len(chunked) == len(full)
    assert np.array_equal(
        np.sort(chunked.numpy(), axis=0), np.sort(full.numpy(), axis=0)
    )
    zero = stos_data._near_segment(a, a, 1.0)
    assert len(zero) > 0


def test_compact_mixed_scroll_and_grown() -> None:
    split = split_guard.load_split(verify_hashes=True)
    seed = split_guard.build_partition_table(
        "train_seed", split=split, labels_path=split_guard.LABELS_PATH
    )
    ink = seed.filter(pc.equal(seed["label"], "ink"))
    neg = seed.filter(pc.not_equal(seed["label"], "ink"))
    human = pa.concat_tables([ink.slice(0, 60), neg.slice(0, 60)])
    grown = pa.concat_tables([ink.slice(60, 20), neg.slice(60, 20)])
    del seed, ink, neg
    grown = grown.set_column(
        grown.schema.get_field_index("grown"),
        "grown",
        pa.array([True] * grown.num_rows, type=grown.schema.field("grown").type),
    )
    sid_idx = grown.schema.get_field_index("scribble_id")
    grown = grown.set_column(
        sid_idx,
        "scribble_id",
        pa.array(
            [f"grown_test_{i}" for i in range(grown.num_rows)],
            type=grown.schema.field("scribble_id").type,
        ),
    )
    mixed = pa.concat_tables([human, grown])
    scroll_idx = mixed.schema.get_field_index("scroll")
    scrolls = ["PHerc1667"] * (mixed.num_rows - 10) + ["OTHER_SCROLL"] * 10
    mixed = mixed.set_column(
        scroll_idx, "scroll", pa.array(scrolls, type=mixed.schema.field("scroll").type)
    )
    with tempfile.TemporaryDirectory(prefix="stos_compact_mixed_") as td:
        path = Path(td) / "mixed.parquet"
        pq.write_table(mixed, path, compression="snappy", row_group_size=16)
        old = stos_data.load_labels(
            path, scroll="PHerc1667", tube_radius=1.0, compact_cells=False
        )
        new = stos_data.load_labels(
            path, scroll="PHerc1667", tube_radius=1.0, compact_cells=True
        )
        assert old.points_zyx_N3.shape == new.points_zyx_N3.shape
        assert np.array_equal(old.points_zyx_N3, new.points_zyx_N3)
        assert np.array_equal(old.ink_N, new.ink_N)
        assert np.array_equal(old.scribble_N, new.scribble_N)
        assert np.array_equal(old.category_N, new.category_N)
        assert np.array_equal(old.grown_N, new.grown_N)
        assert bool(new.grown_N.any()) and bool((~new.grown_N).any())
        assert np.allclose(old.anchor_cat_probs_C, new.anchor_cat_probs_C)


def main() -> int:
    tests = [
        ("drop_overlap_equivalence", test_drop_overlap_equivalence),
        ("partition_tables_streamed_counts", test_partition_tables_streamed_counts),
        ("compact_vs_default_on_small_real_parquet", test_compact_vs_default_on_small_real_parquet),
        ("near_segment_chunking_equivalence", test_near_segment_chunking_equivalence),
        ("compact_mixed_scroll_and_grown", test_compact_mixed_scroll_and_grown),
    ]
    for name, fn in tests:
        fn()
        print(f"PASS {name}", flush=True)
    print("ALL_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
