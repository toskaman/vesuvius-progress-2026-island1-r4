#!/usr/bin/env python3
"""Unit tests for the P0/P1/P2 R4 fixes (no external network, no PHerc0139 volume)."""
from __future__ import annotations

import functools
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import tempfile
import threading
import time
import types
import zlib

import numpy as np
import torch

from vesuvius.ink_detection.stos.infer import _read_aligned_windows, infer_bbox
from vesuvius.ink_detection.stos.model import stos, stos_config
from vesuvius.ink_detection import volume_io
from vesuvius.ink_detection.volume_io import (
    CroppedVolumeView,
    RemoteZarrVolume,
    get_remote_stats,
    open_volume,
    open_volume_root,
    reset_remote_stats,
    select_volume_level,
)
import split_guard
from r4_eval import average_precision, best_f_beta, block_bootstrap, max_crop_side_vox, block_side_vox


class FakeParent:
    def __init__(self, data: np.ndarray, spacing_um: float = 2.399) -> None:
        self.data = data.copy()
        self.shape = tuple(int(v) for v in data.shape)
        self.full_shape = self.shape
        self.dtype = np.dtype(data.dtype)
        self.chunks = (16, 16, 16)
        self.fill_value = 0
        self.spacing_um = spacing_um
        self.reads: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
        self.voxel_reads: list[tuple[int, int, int]] = []
        self.read_region_calls = 0

    def read_regions(self, regions, *, out=None):
        self.read_region_calls += 1
        if out is None:
            out = [np.zeros(size, dtype=self.dtype) for _, size in regions]
        for (start, size), dst in zip(regions, out, strict=True):
            self.reads.append((tuple(int(v) for v in start), tuple(int(v) for v in size)))
            z0, y0, x0 = (int(v) for v in start)
            dz, dy, dx = (int(v) for v in size)
            dst.fill(self.fill_value)
            gz0, gy0, gx0 = max(z0, 0), max(y0, 0), max(x0, 0)
            gz1, gy1, gx1 = min(z0 + dz, self.shape[0]), min(y0 + dy, self.shape[1]), min(x0 + dx, self.shape[2])
            if gz1 <= gz0 or gy1 <= gy0 or gx1 <= gx0:
                continue
            dst[
                gz0 - z0 : gz1 - z0,
                gy0 - y0 : gy1 - y0,
                gx0 - x0 : gx1 - x0,
            ] = self.data[gz0:gz1, gy0:gy1, gx0:gx1]
        return out

    def __getitem__(self, selection):
        return self.data[selection]

    def read_voxels(self, gz, gy, gx):
        gz = np.asarray(gz, dtype=np.int64)
        gy = np.asarray(gy, dtype=np.int64)
        gx = np.asarray(gx, dtype=np.int64)
        self.voxel_reads.extend(zip(gz.tolist(), gy.tolist(), gx.tolist(), strict=True))
        out = np.zeros(len(gz), dtype=self.dtype)
        inb = (gz >= 0) & (gz < self.shape[0]) & (gy >= 0) & (gy < self.shape[1]) & (gx >= 0) & (gx < self.shape[2])
        out[inb] = self.data[gz[inb], gy[inb], gx[inb]]
        return out


def test_cropped_view_readonly() -> None:
    rng = np.random.default_rng(7)
    data = rng.integers(0, 256, size=(32, 32, 32), dtype=np.uint8)
    parent = FakeParent(data)
    crop = (8, 8, 8, 24, 24, 24)
    view = CroppedVolumeView(parent, crop)
    assert view.shape == (16, 16, 16)
    local = np.zeros((24, 24, 24), dtype=np.uint8)
    view.read_bbox_into((-4, -4, -4, 20, 20, 20), local)
    assert local.shape == (24, 24, 24)
    assert np.all(local[:4] == 0) and np.all(local[:, :4] == 0) and np.all(local[:, :, :4] == 0)
    assert np.array_equal(local[4:20, 4:20, 4:20], data[8:24, 8:24, 8:24])
    assert np.array_equal(view[:, :, :], data[8:24, 8:24, 8:24])
    for start, size in parent.reads:
        assert start[0] >= 8 and start[1] >= 8 and start[2] >= 8
        assert start[0] + size[0] <= 24 and start[1] + size[1] <= 24 and start[2] + size[2] <= 24
    # Perturbation outside the crop must not change any view read.
    data_b = data.copy()
    data_b[:8, :, :] = 255
    data_b[24:, :, :] = 123
    data_b[:, :8, :] = 200
    data_b[:, 24:, :] = 77
    data_b[:, :, :8] = 55
    data_b[:, :, 24:] = 99
    parent_b = FakeParent(data_b)
    view_b = CroppedVolumeView(parent_b, crop)
    assert np.array_equal(view_b[:, :, :], view[:, :, :])
    vox = view.read_voxels(
        np.array([-1, 0, 15]),
        np.array([-1, 0, 15]),
        np.array([-1, 0, 15]),
    )
    assert vox[0] == 0 and vox[1] == data[8, 8, 8] and vox[2] == data[23, 23, 23]
    assert all(
        p[0] >= 8 and p[1] >= 8 and p[2] >= 8 and p[0] < 24 and p[1] < 24 and p[2] < 24
        for p in parent.voxel_reads
    )
    # Multiple regions must be dispatched to the parent in one batched call.
    parent_b = FakeParent(data)
    view_batch = CroppedVolumeView(parent_b, crop)
    outs = view_batch.read_regions([((0, 0, 0), (4, 4, 4)), ((4, 4, 4), (4, 4, 4))])
    assert parent_b.read_region_calls == 1
    assert np.array_equal(outs[0], data[8:12, 8:12, 8:12])
    assert np.array_equal(outs[1], data[12:16, 12:16, 12:16])
    try:
        CroppedVolumeView(parent, (-1, 8, 8, 24, 24, 24))
        raise AssertionError("expected out-of-parent crop bbox to fail")
    except ValueError:
        pass


def test_infer_invariance_outside_crop() -> None:
    torch.manual_seed(11)
    rng = np.random.default_rng(12)
    data = rng.integers(0, 256, size=(64, 64, 64), dtype=np.uint8)
    data_b = data.copy()
    data_b[:16, :, :] = 0
    data_b[48:, :, :] = 255
    data_b[:, :16, :] = 210
    data_b[:, 48:, :] = 3
    data_b[:, :, :16] = 90
    data_b[:, :, 48:] = 140
    crop = (16, 16, 16, 48, 48, 48)
    parent_a = FakeParent(data)
    parent_b = FakeParent(data_b)
    view_a = CroppedVolumeView(parent_a, crop)
    view_b = CroppedVolumeView(parent_b, crop)
    config = stos_config(
        view_side=32,
        field_stride=4,
        net="residual",
        widths=(4, 4, 8, 8, 8, 8),
        field_width=8,
        ink_head="prototypes",
        norm="spacing",
        standardization="view",
        attention=0,
    )
    model = stos(config)
    model.eval()
    with torch.inference_mode():
        out_a = infer_bbox(
            model, view_a, (0, 0, 0, 32, 32, 32),
            batch_size=2, step=16, device=torch.device("cpu"),
            use_autocast=False, output_stride=1, spacing_um=2.399,
        )
        out_b = infer_bbox(
            model, view_b, (0, 0, 0, 32, 32, 32),
            batch_size=2, step=16, device=torch.device("cpu"),
            use_autocast=False, output_stride=1, spacing_um=2.399,
        )
    diff = float(np.max(np.abs(out_a - out_b)))
    assert diff == 0.0, f"outside-crop perturbation leaked: {diff}"
    assert out_a.shape == (32, 32, 32) and np.isfinite(out_a).all()
    for parent in (parent_a, parent_b):
        for start, size in parent.reads:
            assert start[0] >= 16 and start[1] >= 16 and start[2] >= 16
            assert start[0] + size[0] <= 48 and start[1] + size[1] <= 48 and start[2] + size[2] <= 48

    # Non-MASK_TILE-aligned crop: padding voxels must be invalid, not valid=True.
    crop_na = (16, 17, 19, 46, 47, 49)  # 30^3, not divisible by 8
    data_na_b = data.copy()
    data_na_b[:16, :, :] = 0
    data_na_b[46:, :, :] = 255
    data_na_b[:, :17, :] = 210
    data_na_b[:, 47:, :] = 3
    data_na_b[:, :, :19] = 90
    data_na_b[:, :, 49:] = 140
    view_na_a = CroppedVolumeView(FakeParent(data), crop_na)
    view_na_b = CroppedVolumeView(FakeParent(data_na_b), crop_na)
    raw_w, valid_w = _read_aligned_windows(
        view_na_a, [(0, 0, 0), (0, 0, 1)], 32, torch.device("cpu")
    )
    assert raw_w.shape[0] == 2 and valid_w.shape == raw_w.shape
    assert not bool(valid_w[:, :, 30:, :].any())
    assert not bool(valid_w[:, :, :, 30:].any())
    assert bool(valid_w[:, :, :30, :30].any())
    assert not bool(valid_w[:, 30:, :, :].any())
    with torch.inference_mode():
        out_na_a = infer_bbox(
            model, view_na_a, (0, 0, 0, 30, 30, 30),
            batch_size=2, step=16, device=torch.device("cpu"),
            use_autocast=False, output_stride=4, spacing_um=2.399,
        )
        out_na_b = infer_bbox(
            model, view_na_b, (0, 0, 0, 30, 30, 30),
            batch_size=2, step=16, device=torch.device("cpu"),
            use_autocast=False, output_stride=4, spacing_um=2.399,
        )
    assert float(np.max(np.abs(out_na_a - out_na_b))) == 0.0
    assert out_na_a.shape == (8, 8, 8)
    # Invalid spacing is rejected.
    for bad_spacing in (None, 0.0, -1.0, float("nan")):
        try:
            with torch.inference_mode():
                infer_bbox(
                    model, view_na_a, (0, 0, 0, 8, 8, 8),
                    batch_size=1, step=4, device=torch.device("cpu"),
                    use_autocast=False, spacing_um=bad_spacing,
                )
            raise AssertionError(f"expected spacing {bad_spacing!r} to fail")
        except ValueError:
            pass


class QuietHandler(SimpleHTTPRequestHandler):
    flaky_counts: dict[str, int] = {}
    lock = threading.Lock()

    def log_message(self, format, *args):  # noqa: A003
        return None

    def do_GET(self):
        if self.path == "/flaky":
            with self.lock:
                count = self.flaky_counts.get(self.path, 0) + 1
                self.flaky_counts[self.path] = count
            if count <= 2:
                self.send_response(503)
                self.send_header("Retry-After", "0")
                self.end_headers()
                self.wfile.write(b"busy")
                return
            body = b"ok"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        return super().do_GET()


def _write_zarr_array(array_dir: Path, *, shape, chunks, compressor, data_fn) -> bytes:
    array_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "shape": list(shape),
        "chunks": list(chunks),
        "dtype": "|u1",
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": "/",
        "compressor": compressor,
        "zarr_format": 2,
    }
    (array_dir / ".zarray").write_text(json.dumps(meta), encoding="utf-8")
    raw_all = data_fn()
    cz = (shape[0] + chunks[0] - 1) // chunks[0]
    cy = (shape[1] + chunks[1] - 1) // chunks[1]
    cx = (shape[2] + chunks[2] - 1) // chunks[2]
    padded = np.zeros((cz * chunks[0], cy * chunks[1], cx * chunks[2]), dtype=np.uint8)
    padded[: shape[0], : shape[1], : shape[2]] = raw_all
    for iz in range(cz):
        for iy in range(cy):
            for ix in range(cx):
                chunk = np.ascontiguousarray(
                    padded[iz * chunks[0] : (iz + 1) * chunks[0],
                           iy * chunks[1] : (iy + 1) * chunks[1],
                           ix * chunks[2] : (ix + 1) * chunks[2]]
                )
                raw = chunk.tobytes()
                if compressor is None:
                    payload = raw
                elif compressor["id"] == "zlib":
                    payload = zlib.compress(raw, level=int(compressor.get("level", 6)))
                else:
                    import gzip

                    payload = gzip.compress(raw, compresslevel=int(compressor.get("level", 6)))
                chunk_path = array_dir / str(iz) / str(iy) / str(ix)
                chunk_path.parent.mkdir(parents=True, exist_ok=True)
                chunk_path.write_bytes(payload)
    return raw_all


def test_remote_zarr_codecs_pyramid_boot_eviction_and_backoff() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="stos_r4_volume_test_"))
    server = None
    try:
        vol_dir = tmp / "serve" / "PHerc1667" / "volumes" / "20260101000000-2.399um-0.2m-78keV-masked.zarr"
        rng = np.random.default_rng(99)
        data0 = rng.integers(0, 256, size=(4, 4, 4), dtype=np.uint8)
        data1 = rng.integers(0, 256, size=(2, 2, 2), dtype=np.uint8)
        _write_zarr_array(
            vol_dir / "0", shape=(4, 4, 4), chunks=(2, 2, 2),
            compressor={"id": "zlib", "level": 3}, data_fn=lambda: data0,
        )
        _write_zarr_array(
            vol_dir / "1", shape=(2, 2, 2), chunks=(2, 2, 2),
            compressor={"id": "gzip", "level": 3}, data_fn=lambda: data1,
        )
        single_dir = tmp / "serve" / "single-2.399um.zarr"
        _write_zarr_array(
            single_dir, shape=(2, 2, 2), chunks=(2, 2, 2),
            compressor=None, data_fn=lambda: data1,
        )
        handler = functools.partial(QuietHandler, directory=str(tmp / "serve"))
        server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_address[1]}"
        url = base + "/PHerc1667/volumes/20260101000000-2.399um-0.2m-78keV-masked.zarr"
        cache = tmp / "cache_codec"

        z0 = RemoteZarrVolume(url, 0, cache_dir=cache, cache_max_gb=0.01)
        try:
            assert z0.shape == (4, 4, 4)
            assert z0.compressor_id == "zlib"
            assert abs(float(z0.spacing_um) - 2.399) < 1e-9
            out = np.zeros((4, 4, 4), dtype=np.uint8)
            z0.read_bbox_into((0, 0, 0, 4, 4, 4), out)
            assert np.array_equal(out, data0)
        finally:
            z0.close()

        z1 = open_volume(url, 1, cache_dir=tmp / "cache_pyr1", cache_max_gb=0.01)
        try:
            assert z1.shape == (2, 2, 2)
            assert z1.compressor_id == "gzip"
            assert abs(float(z1.spacing_um) - 4.798) < 1e-9
            assert np.array_equal(z1[:, :, :], data1)
        finally:
            z1.close()

        # Direct level URL must also carry the 2**level spacing scale.
        z_direct = RemoteZarrVolume(
            url + "/1", "", cache_dir=tmp / "cache_direct1", cache_max_gb=0.01,
        )
        try:
            assert abs(float(z_direct.spacing_um) - 4.798) < 1e-9
            assert np.array_equal(z_direct[:, :, :], data1)
        finally:
            z_direct.close()

        # Root wrapper: pyramid group and single-array root both work.
        root = open_volume_root(url, cache_dir=tmp / "cache_root", cache_max_gb=0.01)
        try:
            root0 = select_volume_level(root, 0, source=url)
            root1 = select_volume_level(root, 1, source=url)
            assert root0.shape == (4, 4, 4) and root1.shape == (2, 2, 2)
            assert np.array_equal(root1[:, :, :], data1)
        finally:
            root.close()
        single_url = base + "/single-2.399um.zarr"
        single_root = open_volume_root(single_url, cache_dir=tmp / "cache_single", cache_max_gb=0.01)
        try:
            single0 = select_volume_level(single_root, 0, source=single_url)
            assert single0.shape == (2, 2, 2)
            assert np.array_equal(single0[:, :, :], data1)
            single_any = select_volume_level(
                single_root, 3, source=single_url, root_array_is_requested_level=True
            )
            assert single_any is single0
            try:
                select_volume_level(single_root, 1, source=single_url)
                raise AssertionError("expected single-array root level 1 to fail")
            except FileNotFoundError:
                pass
        finally:
            single_root.close()
        try:
            open_volume_root(single_url, cache_dir=tmp / "cache_single_zero", cache_max_gb=0.0)
            raise AssertionError("expected open_volume_root cache_max_gb=0 to fail")
        except ValueError:
            pass

        # Boot eviction: preload the exact URL cache with 2 chunks, limit allows only 1.
        level_url = url + "/0"
        url_hash = hashlib.sha256(level_url.encode("utf-8")).hexdigest()[:16]
        cache_boot = tmp / "cache_boot"
        chunk_dir = cache_boot / "chunks" / url_hash
        for iz in range(2):
            p = chunk_dir / str(iz) / "0" / "0"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x" * 64)
        assert sum(p.stat().st_size for p in chunk_dir.rglob("*") if p.is_file()) == 128
        z2 = RemoteZarrVolume(url, 0, cache_dir=cache_boot, cache_max_gb=100e-9)
        try:
            files = [p for p in chunk_dir.rglob("*") if p.is_file()]
            total = sum(p.stat().st_size for p in files)
            assert total <= 100 and len(files) == 1, (total, len(files))
            out = np.zeros((4, 4, 4), dtype=np.uint8)
            z2.read_bbox_into((0, 0, 0, 4, 4, 4), out)
            assert np.array_equal(out, data0)
        finally:
            z2.close()

        # cache_max_gb=0 is rejected instead of crashing later on first chunk.
        try:
            RemoteZarrVolume(url, 0, cache_dir=tmp / "cache_zero", cache_max_gb=0.0)
            raise AssertionError("expected cache_max_gb=0 to fail")
        except ValueError:
            pass

        # Exponential backoff on 503 with jitter (replace the local time module
        # reference rather than mutating global time.sleep for other threads).
        QuietHandler.flaky_counts.clear()
        z3 = RemoteZarrVolume(url, 0, cache_dir=tmp / "cache_backoff", cache_max_gb=0.01)
        original_time_module = volume_io.time
        sleeps: list[float] = []
        volume_io.time = types.SimpleNamespace(
            sleep=lambda seconds: sleeps.append(float(seconds)),
            perf_counter=time.perf_counter,
            time=time.time,
        )
        try:
            reset_remote_stats()
            payload = z3._http_get(base + "/flaky", allow_missing=False)
            stats = get_remote_stats()
        finally:
            volume_io.time = original_time_module
            z3.close()
        assert payload == b"ok"
        assert len(sleeps) == 2, sleeps
        assert all(0.0 <= s <= 30.0 for s in sleeps)
        assert int(stats["requests"]) == 3, stats
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        shutil.rmtree(tmp, ignore_errors=True)


def test_eval_metrics_and_blocks() -> None:
    y = np.array([1, 0, 1, 0], dtype=np.uint8)
    s = np.array([0.9, 0.8, 0.7, 0.1], dtype=np.float64)
    ap = average_precision(y, s)
    assert abs(ap - (0.5 + 0.5 * (2.0 / 3.0))) < 1e-9, ap
    best_f, best_t = best_f_beta(y, s, beta=0.5)
    assert abs(best_f - (1.25 / 1.5)) < 1e-9 and abs(best_t - 0.9) < 1e-12, (best_f, best_t)
    assert max_crop_side_vox(2.399) == 1042
    assert block_side_vox(2.399) == 1043 and block_side_vox(2.399) * 2.399 / 1000.0 >= 2.5
    pts = np.array([[0, 0, 0], [1, 1, 1], [2000, 0, 0], [2001, 0, 0]], dtype=np.int64)
    boot = block_bootstrap(y[:2], s[:2], pts[:2], spacing_um=2.399, draws=5, seed=1)
    assert boot["block_side_vox"] == 1043
    boot2 = block_bootstrap(y, s, pts, spacing_um=2.399, draws=5, seed=1)
    assert boot2["n_blocks"] == 2 and boot2["draws"] == 5


def test_split_guard_contract() -> None:
    split = split_guard.load_split(verify_hashes=True)
    train_seed = split_guard.build_partition_table("train_seed", split=split, labels_path=split_guard.LABELS_PATH)
    assert train_seed.num_rows == 5081
    assert sorted(str(v) for v in train_seed["scroll"].unique().to_pylist()) == ["PHerc1667"]
    del train_seed
    with tempfile.TemporaryDirectory(prefix="stos_split_guard_") as td:
        absent = Path(td) / "bad_labels.parquet"
        try:
            split_guard.build_partition_table("validation", split=split, labels_path=absent)
            raise AssertionError("custom/unverified labels_path must be rejected")
        except (FileNotFoundError, RuntimeError):
            pass
    # Verify holdout metadata without opening PHerc0139 volume.
    holdout = split_guard.build_partition_table("holdout", split=split)
    assert holdout.num_rows == 1150
    assert sorted(str(v) for v in holdout["scroll"].unique().to_pylist()) == ["PHerc0139"]
    assert set(str(v) for v in holdout["label"].unique().to_pylist()) == {"ink", "no_ink"}


def main() -> int:
    tests = [
        ("cropped_view_readonly", test_cropped_view_readonly),
        ("infer_invariance_outside_crop", test_infer_invariance_outside_crop),
        ("remote_zarr_codecs_pyramid_eviction_backoff", test_remote_zarr_codecs_pyramid_boot_eviction_and_backoff),
        ("eval_metrics_and_blocks", test_eval_metrics_and_blocks),
        ("split_guard_contract", test_split_guard_contract),
    ]
    results = []
    for name, fn in tests:
        t0 = time.perf_counter()
        fn()
        elapsed = round(time.perf_counter() - t0, 3)
        results.append({"test": name, "status": "PASS", "seconds": elapsed})
        print(json.dumps(results[-1]), flush=True)
    print(json.dumps({"status": "ALL_PASS", "tests": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
