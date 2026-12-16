"""Bound HTTP Zarr-v2 reader for the Cycle 4 single-bbox smoke test.

Replaces the vc_reader transport for one public uncompressed Zarr volume while
preserving the small volume_io API used by the vendored ``stos`` code.
Downloads are bounded to requested chunks, cached per volume/resolution on disk,
and use pooled HTTP connections plus a persistent worker pool.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import re
import tempfile
import threading
import time
import zlib
import urllib.error
import urllib.request
from typing import Any

import numpy as np

try:  # urllib3 is present in the project Python environment.
    import urllib3
except Exception:  # pragma: no cover - fallback for minimal environments
    urllib3 = None

_PUBLIC_S3_VOLUME_SUBSTRING = "vesuvius-challenge-open-data"
_USER_AGENT = "stos-cycle4-smoke/1.0"
_STATS_LOCK = threading.Lock()
_STATS: dict[str, float] = {
    "requests": 0,
    "download_chunks": 0,
    "cache_hits": 0,
    "missing_chunks": 0,
    "missing_cache_hits": 0,
    "download_bytes": 0,
    "download_seconds": 0.0,
    "download_wall_seconds": 0.0,
    "metadata_seconds": 0.0,
    "read_calls": 0,
    "chunks_requested": 0,
}


def reset_remote_stats() -> None:
    with _STATS_LOCK:
        for key in _STATS:
            _STATS[key] = 0.0 if key.endswith("seconds") else 0


def get_remote_stats() -> dict[str, float]:
    with _STATS_LOCK:
        return dict(_STATS)


def _add_stat(key: str, value: float = 1.0) -> None:
    with _STATS_LOCK:
        _STATS[key] += value


def normalized_source_path(volume_path: str | Path) -> str:
    """Resolve local path aliases while preserving remote source URLs."""
    volume_path = str(volume_path)
    if "://" in volume_path:
        return volume_path.rstrip("/")
    return str(Path(volume_path).expanduser().resolve())


def _safe_replace(
    tmp: Path,
    path: Path,
    *,
    expected_size: int | None = None,
    validate_json: bool = False,
) -> bool:
    """Replace atomically; tolerate a concurrent valid file on Windows."""
    last_error: OSError | None = None
    for attempt in range(4):
        try:
            os.replace(tmp, path)
            return True
        except PermissionError as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(0.02 * (attempt + 1))
    try:
        if path.is_file():
            if expected_size is not None and path.stat().st_size == expected_size:
                return False
            if validate_json:
                json.loads(path.read_text(encoding="utf-8"))
                return False
    except Exception:
        pass
    assert last_error is not None
    raise last_error


def _decode_bytes_with_codec(codec: Any, payload: bytes) -> bytes:
    raw = np.frombuffer(payload, dtype=np.uint8)
    decoded = codec.decode(raw)
    if isinstance(decoded, (bytes, bytearray, memoryview)):
        return bytes(decoded)
    return np.ascontiguousarray(decoded, dtype=np.uint8).tobytes()


def _codec_from_metadata(compressor: Any) -> Any:
    """Return a Zarr v2 chunk decoder (numcodecs if available, stdlib zlib/gzip)."""
    if compressor is None:
        return None
    if not isinstance(compressor, dict):
        raise ValueError(f"unsupported Zarr compressor metadata: {compressor!r}")
    cid = str(compressor.get("id", "")).lower()
    try:
        import numcodecs  # type: ignore
    except Exception:
        numcodecs = None
    if numcodecs is not None:
        try:
            return numcodecs.get_codec(compressor)
        except Exception as exc:
            raise ValueError(f"unsupported Zarr compressor {compressor!r}: {exc}") from exc
    if cid == "zlib":
        level = int(compressor.get("level", 6))

        class _ZlibCodec:
            def decode(self, data: np.ndarray) -> bytes:
                return zlib.decompress(data.tobytes())

        return _ZlibCodec()
    if cid == "gzip":
        class _GzipCodec:
            def decode(self, data: np.ndarray) -> bytes:
                return gzip.decompress(data.tobytes())

        return _GzipCodec()
    raise RuntimeError(
        f"Zarr compressor {cid!r} requires numcodecs (not installed); "
        "only uncompressed, zlib, or gzip chunks are supported locally"
    )


def _resolution_text(resolution: int | str | None) -> str:
    text = "" if resolution is None else str(resolution).strip()
    if text == "":
        return ""
    if not text.isdigit():
        raise ValueError(f"resolution {resolution!r}: expected non-negative integer pyramid level")
    return str(int(text))


class RemoteZarrVolume:
    """HTTP Zarr v2 array (uncompressed/zlib/gzip) with a bounded disk cache."""

    def __init__(
        self,
        url: str,
        resolution: int | str = 0,
        *,
        cache_dir: str | Path | None = None,
        cache_max_gb: float | None = 50.0,
        timeout: float = 90.0,
        threads: int | None = None,
    ) -> None:
        if cache_max_gb is not None and cache_max_gb <= 0:
            raise ValueError("cache_max_gb must be positive or None")
        self.source = normalized_source_path(url)
        if not self.source.startswith(("http://", "https://")):
            raise ValueError(f"remote HTTP(S) Zarr URL required, got {self.source!r}")
        resolution_text = _resolution_text(resolution)
        self.resolution = resolution_text if resolution_text == "" else int(resolution_text)
        self.level_url = self.source if resolution_text == "" else f"{self.source}/{resolution_text}"
        spacing_match = re.search(r"-(\d+(?:\.\d+)?)um-", self.source)
        base_spacing = float(spacing_match.group(1)) if spacing_match else None
        effective_level: int | None = None
        if resolution_text != "":
            effective_level = int(resolution_text)
        else:
            trailing = re.search(r"/(\d+)$", self.source)
            if trailing:
                effective_level = int(trailing.group(1))
        if base_spacing is not None and effective_level is not None and effective_level > 0:
            base_spacing *= float(2 ** effective_level)
        self.spacing_um = base_spacing
        self.timeout = float(timeout)
        resolved_threads = threads if threads is not None else os.environ.get("VESUVIUS_HTTP_THREADS", "8")
        self.threads = max(1, int(resolved_threads))
        self.url_hash = hashlib.sha256(self.level_url.encode("utf-8")).hexdigest()[:16]
        if cache_dir is None:
            env_cache = os.environ.get("VESUVIUS_CACHE_DIR")
            cache_dir = (
                Path(env_cache)
                if env_cache
                else Path(tempfile.gettempdir()) / "vesuvius_stos_smoke_cache"
            )
        self.cache_dir = Path(cache_dir)
        self.chunks_root_dir = self.cache_dir / "chunks"
        self.chunk_cache_dir = self.chunks_root_dir / self.url_hash
        self.metadata_cache_dir = self.cache_dir / "metadata"
        self.cache_max_bytes = None if cache_max_gb is None else int(float(cache_max_gb) * 1e9)
        self.chunk_cache_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_lock = threading.Lock()
        self._missing_lock = threading.Lock()
        self._missing_chunks: set[tuple[int, int, int]] = set()
        self._mem_cache: OrderedDict[tuple[int, int, int], bytes] = OrderedDict()
        self._mem_cache_bytes = 0
        self._mem_cache_max_chunks = max(16, int(os.environ.get("VESUVIUS_MEM_CACHE_CHUNKS", "256")))
        self._closed = False
        self._http: Any = None
        if urllib3 is not None:
            self._http = urllib3.PoolManager(
                num_pools=max(4, self.threads),
                maxsize=max(4, self.threads),
                block=False,
                retries=urllib3.Retry(total=False, redirect=5),
            )
        self._pool = ThreadPoolExecutor(max_workers=self.threads, thread_name_prefix="zarr-http")
        try:
            self._metadata = json.loads(self._fetch_metadata())
            meta = self._metadata
            if meta.get("zarr_format") != 2:
                raise ValueError(f"{self.level_url}: expected Zarr format 2, got {meta.get('zarr_format')!r}")
            if meta.get("filters") not in (None, []):
                raise ValueError(f"{self.level_url}: filters are not supported")
            self._codec = _codec_from_metadata(meta.get("compressor"))
            self.compressor_id = None if meta.get("compressor") is None else str(meta.get("compressor", {}).get("id", ""))
            if meta.get("order", "C") != "C":
                raise ValueError(f"{self.level_url}: expected C order, got {meta.get('order')!r}")
            self.dimension_separator = str(meta.get("dimension_separator", "."))
            if self.dimension_separator not in ("/", "."):
                raise ValueError(f"unsupported dimension_separator {self.dimension_separator!r}")
            shape = tuple(int(v) for v in meta["shape"])
            chunks = tuple(int(v) for v in meta["chunks"])
            if len(shape) != 3 or len(chunks) != 3:
                raise ValueError(f"{self.level_url}: expected 3D array, got shape={shape} chunks={chunks}")
            self.shape = (shape[0], shape[1], shape[2])
            self.chunks = (chunks[0], chunks[1], chunks[2])
            self.full_shape = shape
            self.dtype = np.dtype(meta["dtype"])
            self.fill_value = 0 if meta.get("fill_value", 0) is None else meta.get("fill_value", 0)
            self.itemsize = int(self.dtype.itemsize)
            self.chunk_nbytes = int(np.prod(self.chunks)) * self.itemsize
            self._cache_bytes = self._scan_cache_bytes()
            if self.cache_max_bytes is not None and self._cache_bytes > self.cache_max_bytes:
                with self._cache_lock:
                    self._evict_locked(0, keep_path=self.chunk_cache_dir / "__boot_keep__")
                if self._cache_bytes > self.cache_max_bytes:
                    raise RuntimeError(
                        f"existing cache {self._cache_bytes} bytes exceeds limit {self.cache_max_bytes} bytes"
                    )
        except BaseException:
            self.close()
            raise

    def _fetch_metadata(self) -> str:
        cache_path = self.metadata_cache_dir / f"{self.url_hash}.zarray.json"
        if cache_path.is_file():
            try:
                return cache_path.read_text(encoding="utf-8")
            except OSError:
                pass
        t0 = time.perf_counter()
        data = self._http_get(f"{self.level_url}/.zarray", allow_missing=False)
        elapsed = time.perf_counter() - t0
        _add_stat("metadata_seconds", elapsed)
        assert data is not None
        text = data.decode("utf-8")
        tmp = cache_path.with_name(f"{cache_path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_text(text, encoding="utf-8")
            replaced = _safe_replace(tmp, cache_path, validate_json=True)
            if not replaced:
                return cache_path.read_text(encoding="utf-8")
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        return text

    def _http_get(self, url: str, *, allow_missing: bool = False) -> bytes | None:
        headers = {"User-Agent": _USER_AGENT}
        attempts = 6
        last_error: BaseException | None = None
        retry_after: float | None = None
        for attempt in range(attempts):
            _add_stat("requests")
            retry_after = None
            try:
                if self._http is not None:
                    response = self._http.request(
                        "GET",
                        url,
                        headers=headers,
                        timeout=urllib3.Timeout(connect=self.timeout, read=self.timeout),
                        preload_content=True,
                        redirect=True,
                    )
                    status = int(response.status)
                    data = bytes(response.data)
                    raw_retry = response.headers.get("Retry-After")
                    response.release_conn()
                    if status == 200:
                        return data
                    if status == 404 and allow_missing:
                        return None
                    if status in (400, 401, 403, 404):
                        raise RuntimeError(f"HTTP {status} for {url}")
                    if status != 429 and not (500 <= status < 600):
                        raise RuntimeError(f"HTTP {status} for {url}")
                    if raw_retry:
                        try:
                            retry_after = max(0.0, float(raw_retry))
                        except ValueError:
                            retry_after = None
                    last_error = RuntimeError(f"HTTP {status} for {url}")
                else:
                    request = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        return response.read()
            except urllib.error.HTTPError as exc:
                if allow_missing and exc.code == 404:
                    return None
                last_error = exc
                if exc.code in (400, 401, 403, 404):
                    raise
                if exc.code != 429 and not (500 <= exc.code < 600):
                    raise
                raw_retry = exc.headers.get("Retry-After") if exc.headers is not None else None
                if raw_retry:
                    try:
                        retry_after = max(0.0, float(raw_retry))
                    except ValueError:
                        retry_after = None
            except RuntimeError:
                raise
            except Exception as exc:  # urllib3 / socket / timeout
                last_error = exc
            if attempt + 1 < attempts:
                backoff = min(30.0, (2.0 ** attempt) * (0.5 + random.random()))
                if retry_after is not None:
                    backoff = max(backoff, min(30.0, retry_after))
                time.sleep(backoff)
        assert last_error is not None
        raise last_error

    def _scan_cache_bytes(self) -> int:
        total = 0
        if self.chunks_root_dir.is_dir():
            stack = [self.chunks_root_dir]
            while stack:
                directory = stack.pop()
                try:
                    with os.scandir(directory) as entries:
                        for entry in entries:
                            try:
                                if entry.is_dir(follow_symlinks=False):
                                    stack.append(Path(entry.path))
                                elif entry.is_file(follow_symlinks=False) and not entry.name.endswith(".tmp"):
                                    total += entry.stat(follow_symlinks=False).st_size
                            except OSError:
                                continue
                except OSError:
                    continue
        return total

    def _chunk_path(self, cz: int, cy: int, cx: int) -> Path:
        return self.chunk_cache_dir / str(cz) / str(cy) / str(cx)

    def _missing_path(self, cz: int, cy: int, cx: int) -> Path:
        path = self._chunk_path(cz, cy, cx)
        return path.with_name(path.name + ".missing")

    def _chunk_url(self, cz: int, cy: int, cx: int) -> str:
        if self.dimension_separator == "/":
            return f"{self.level_url}/{cz}/{cy}/{cx}"
        return f"{self.level_url}/{cz}.{cy}.{cx}"

    def _remember_chunk_locked(self, key: tuple[int, int, int], data: bytes) -> None:
        old = self._mem_cache.pop(key, None)
        if old is not None:
            self._mem_cache_bytes -= len(old)
        self._mem_cache[key] = data
        self._mem_cache_bytes += len(data)
        while len(self._mem_cache) > self._mem_cache_max_chunks:
            _, evicted = self._mem_cache.popitem(last=False)
            self._mem_cache_bytes -= len(evicted)

    def _read_cached_chunk(self, key: tuple[int, int, int]) -> tuple[str, bytes | None]:
        with self._cache_lock:
            cached = self._mem_cache.get(key)
            if cached is not None:
                self._mem_cache.move_to_end(key)
                return "hit", cached
        with self._missing_lock:
            if key in self._missing_chunks:
                return "missing_cache", None
        cz, cy, cx = key
        path = self._chunk_path(cz, cy, cx)
        if path.is_file():
            try:
                data = path.read_bytes()
                if len(data) == self.chunk_nbytes:
                    try:
                        if time.time() - path.stat().st_mtime > 60.0:
                            os.utime(path, None)
                    except OSError:
                        pass
                    with self._cache_lock:
                        self._remember_chunk_locked(key, data)
                    return "hit", data
            except OSError:
                pass
        if self._missing_path(cz, cy, cx).is_file():
            with self._missing_lock:
                self._missing_chunks.add(key)
            return "missing_cache", None
        return "miss", None

    def _evict_locked(self, incoming_bytes: int, keep_path: Path) -> None:
        if self.cache_max_bytes is None:
            return
        if incoming_bytes > self.cache_max_bytes:
            raise RuntimeError(
                f"chunk size {incoming_bytes} exceeds cache limit {self.cache_max_bytes}"
            )
        candidates: list[tuple[float, int, Path]] = []
        scanned_total = 0
        if self.chunks_root_dir.is_dir():
            stack = [self.chunks_root_dir]
            while stack:
                directory = stack.pop()
                try:
                    with os.scandir(directory) as entries:
                        for entry in entries:
                            try:
                                if entry.is_dir(follow_symlinks=False):
                                    stack.append(Path(entry.path))
                                    continue
                                if not entry.is_file(follow_symlinks=False):
                                    continue
                            except OSError:
                                continue
                            path = Path(entry.path)
                            if entry.name.endswith(".tmp") or entry.name.endswith(".missing"):
                                continue
                            try:
                                info = entry.stat(follow_symlinks=False)
                            except OSError:
                                continue
                            if info.st_size == 0:
                                if path != keep_path:
                                    try:
                                        path.unlink()
                                    except OSError:
                                        pass
                                continue
                            scanned_total += info.st_size
                            if path == keep_path:
                                continue
                            candidates.append((info.st_mtime, info.st_size, path))
                except OSError:
                    continue
        candidates.sort(key=lambda item: item[0])
        total = scanned_total
        if total + incoming_bytes <= self.cache_max_bytes:
            self._cache_bytes = total
            return
        low_watermark = int(self.cache_max_bytes * 0.90)
        target = min(low_watermark, self.cache_max_bytes - incoming_bytes)
        for _, size, path in candidates:
            if total <= target:
                break
            try:
                path.unlink()
                total -= size
            except OSError:
                pass
        self._cache_bytes = max(0, total)

    def _download_chunk(self, key: tuple[int, int, int]) -> bytes | None:
        cz, cy, cx = key
        with self._missing_lock:
            if key in self._missing_chunks:
                return None
        url = self._chunk_url(cz, cy, cx)
        t0 = time.perf_counter()
        try:
            data = self._http_get(url, allow_missing=True)
        finally:
            _add_stat("download_seconds", time.perf_counter() - t0)
        if data is None:
            with self._missing_lock:
                self._missing_chunks.add(key)
            marker = self._missing_path(cz, cy, cx)
            marker.parent.mkdir(parents=True, exist_ok=True)
            try:
                marker.touch(exist_ok=True)
            except OSError:
                pass
            _add_stat("missing_chunks")
            return None
        wire_bytes = len(data)
        if self._codec is not None:
            try:
                data = _decode_bytes_with_codec(self._codec, data)
            except Exception as exc:
                raise ValueError(f"{url}: failed to decode compressed chunk: {exc}") from exc
        if len(data) != self.chunk_nbytes:
            raise ValueError(
                f"{url}: chunk has {len(data)} bytes, expected {self.chunk_nbytes} "
                f"(shape={self.chunks}, dtype={self.dtype})"
            )
        path = self._chunk_path(cz, cy, cx)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            tmp.write_bytes(data)
            with self._cache_lock:
                old_size = path.stat().st_size if path.is_file() else 0
                base = max(0, self._cache_bytes - old_size)
                if self.cache_max_bytes is not None and base + len(data) > self.cache_max_bytes:
                    self._evict_locked(len(data), keep_path=path)
                    base = max(0, self._cache_bytes - old_size)
                    if base + len(data) > self.cache_max_bytes:
                        raise RuntimeError(
                            f"disk cache limit exceeded ({base + len(data)} > {self.cache_max_bytes} bytes)"
                        )
                _safe_replace(tmp, path, expected_size=len(data))
                self._cache_bytes = base + len(data)
                self._remember_chunk_locked(key, data)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
        _add_stat("download_chunks")
        _add_stat("download_bytes", wire_bytes)
        return data

    def _load_chunks(self, keys: set[tuple[int, int, int]]) -> dict[tuple[int, int, int], bytes | None]:
        ordered = sorted(keys)
        if not ordered:
            return {}
        _add_stat("read_calls")
        _add_stat("chunks_requested", len(ordered))
        results: dict[tuple[int, int, int], bytes | None] = {}
        to_fetch: list[tuple[int, int, int]] = []
        for key in ordered:
            status, data = self._read_cached_chunk(key)
            if status == "hit":
                results[key] = data
                _add_stat("cache_hits")
            elif status == "missing_cache":
                results[key] = None
                _add_stat("missing_cache_hits", 1.0)
            else:
                to_fetch.append(key)
        if not to_fetch:
            return results
        wall_t0 = time.perf_counter()
        if len(to_fetch) == 1:
            fetched = [self._download_chunk(to_fetch[0])]
        else:
            fetched = list(self._pool.map(self._download_chunk, to_fetch))
        _add_stat("download_wall_seconds", time.perf_counter() - wall_t0)
        results.update(zip(to_fetch, fetched, strict=True))
        return results

    def prefetch_bbox(self, bbox_zyx: tuple[int, int, int, int, int, int]) -> list[tuple[int, int, int]]:
        """Download every chunk intersecting a ZYX bbox without materializing it."""
        bz0, by0, bx0, bz1, by1, bx1 = (int(v) for v in bbox_zyx)
        z0, y0, x0 = max(bz0, 0), max(by0, 0), max(bx0, 0)
        z1 = min(bz1, self.shape[0])
        y1 = min(by1, self.shape[1])
        x1 = min(bx1, self.shape[2])
        if z1 <= z0 or y1 <= y0 or x1 <= x0:
            return []
        c0, c1, c2 = self.chunks
        keys = {
            (cz, cy, cx)
            for cz in range(z0 // c0, (z1 - 1) // c0 + 1)
            for cy in range(y0 // c1, (y1 - 1) // c1 + 1)
            for cx in range(x0 // c2, (x1 - 1) // c2 + 1)
        }
        self._load_chunks(keys)
        return sorted(keys)

    def read_regions(
        self,
        regions: list[tuple[tuple[int, int, int], tuple[int, int, int]]],
        *,
        out: list[np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        if out is None:
            outputs = [
                np.zeros(tuple(int(v) for v in size_3), dtype=self.dtype)
                for _, size_3 in regions
            ]
        else:
            outputs = out
            if len(outputs) != len(regions):
                raise ValueError("out must match regions length")
        s0, s1, s2 = self.shape
        c0, c1, c2 = self.chunks
        operations: list[tuple[tuple[int, int, int], int, int, int, int, int, int, int, int, int, int, int, int, int, int]] = []
        keys: set[tuple[int, int, int]] = set()
        for idx, ((start_3, size_3), dst) in enumerate(zip(regions, outputs, strict=True)):
            z0, y0, x0 = (int(v) for v in start_3)
            dz, dy, dx = (int(v) for v in size_3)
            if dst.shape != (dz, dy, dx):
                raise ValueError(f"out[{idx}] shape {dst.shape} does not match region {(dz, dy, dx)}")
            if dst.dtype != self.dtype:
                raise ValueError(f"out[{idx}] dtype {dst.dtype} does not match volume dtype {self.dtype}")
            dst.fill(self.fill_value)
            gz0, gy0, gx0 = max(z0, 0), max(y0, 0), max(x0, 0)
            gz1, gy1, gx1 = min(z0 + dz, s0), min(y0 + dy, s1), min(x0 + dx, s2)
            if gz1 <= gz0 or gy1 <= gy0 or gx1 <= gx0:
                continue
            for cz in range(gz0 // c0, (gz1 - 1) // c0 + 1):
                cz0, cz1 = max(gz0, cz * c0), min(gz1, (cz + 1) * c0)
                lz0, lz1 = cz0 - cz * c0, cz1 - cz * c0
                oz0, oz1 = cz0 - z0, cz1 - z0
                for cy in range(gy0 // c1, (gy1 - 1) // c1 + 1):
                    cy0, cy1 = max(gy0, cy * c1), min(gy1, (cy + 1) * c1)
                    ly0, ly1 = cy0 - cy * c1, cy1 - cy * c1
                    oy0, oy1 = cy0 - y0, cy1 - y0
                    for cx in range(gx0 // c2, (gx1 - 1) // c2 + 1):
                        cx0, cx1 = max(gx0, cx * c2), min(gx1, (cx + 1) * c2)
                        lx0, lx1 = cx0 - cx * c2, cx1 - cx * c2
                        ox0, ox1 = cx0 - x0, cx1 - x0
                        key = (cz, cy, cx)
                        keys.add(key)
                        operations.append(
                            (
                                key,
                                idx,
                                oz0,
                                oz1,
                                oy0,
                                oy1,
                                ox0,
                                ox1,
                                lz0,
                                lz1,
                                ly0,
                                ly1,
                                lx0,
                                lx1,
                            )
                        )
        chunk_data = self._load_chunks(keys)
        for (
            key,
            idx,
            oz0,
            oz1,
            oy0,
            oy1,
            ox0,
            ox1,
            lz0,
            lz1,
            ly0,
            ly1,
            lx0,
            lx1,
        ) in operations:
            data = chunk_data.get(key)
            if data is None:
                continue
            chunk = np.frombuffer(data, dtype=self.dtype).reshape(self.chunks)
            outputs[idx][oz0:oz1, oy0:oy1, ox0:ox1] = chunk[lz0:lz1, ly0:ly1, lx0:lx1]
        return outputs

    def read_bbox_into(
        self,
        bbox: tuple[int, int, int, int, int, int],
        out_DHW: np.ndarray,
    ) -> None:
        bz0, by0, bx0, bz1, by1, bx1 = (int(v) for v in bbox)
        dz, dy, dx = bz1 - bz0, by1 - by0, bx1 - bx0
        if out_DHW.shape != (dz, dy, dx):
            raise ValueError(f"out shape {out_DHW.shape} does not match bbox {(dz, dy, dx)}")
        self.read_regions([((bz0, by0, bx0), (dz, dy, dx))], out=[out_DHW])

    def __getitem__(self, selection: tuple[slice, slice, slice]) -> np.ndarray:
        if not isinstance(selection, tuple) or len(selection) != 3:
            raise TypeError("expected a 3-tuple of slices")
        bounds = []
        for axis, sl in enumerate(selection):
            if not isinstance(sl, slice):
                raise ValueError("only unit-step slices are supported")
            start, stop, step = sl.indices(self.shape[axis])
            if step != 1:
                raise ValueError("only unit-step slices are supported")
            bounds.append((start, stop))
        (z0, z1), (y0, y1), (x0, x1) = bounds
        out_DHW = np.zeros(
            (max(0, z1 - z0), max(0, y1 - y0), max(0, x1 - x0)),
            dtype=self.dtype,
        )
        if z1 > z0 and y1 > y0 and x1 > x0:
            self.read_bbox_into((z0, y0, x0, z1, y1, x1), out_DHW)
        return out_DHW

    def read_voxels(self, gz_K: np.ndarray, gy_K: np.ndarray, gx_K: np.ndarray) -> np.ndarray:
        gz = np.asarray(gz_K, dtype=np.int64)
        gy = np.asarray(gy_K, dtype=np.int64)
        gx = np.asarray(gx_K, dtype=np.int64)
        out = np.full(len(gz), self.fill_value, dtype=self.dtype)
        if len(gz) == 0:
            return out
        s0, s1, s2 = self.shape
        inb = (gz >= 0) & (gz < s0) & (gy >= 0) & (gy < s1) & (gx >= 0) & (gx < s2)
        idx = np.flatnonzero(inb)
        if len(idx) == 0:
            return out
        c0, c1, c2 = self.chunks
        keys = {
            (int(z // c0), int(y // c1), int(x // c2))
            for z, y, x in zip(gz[idx], gy[idx], gx[idx], strict=True)
        }
        data_map = self._load_chunks(keys)
        for key, data in data_map.items():
            if data is None:
                continue
            cz, cy, cx = key
            mask = (
                (gz[idx] // c0 == cz)
                & (gy[idx] // c1 == cy)
                & (gx[idx] // c2 == cx)
            )
            sel = idx[mask]
            if len(sel) == 0:
                continue
            chunk = np.frombuffer(data, dtype=self.dtype).reshape(self.chunks)
            out[sel] = chunk[
                gz[sel] - cz * c0,
                gy[sel] - cy * c1,
                gx[sel] - cx * c2,
            ]
        return out

    def tiles_nonzero(
        self,
        gz_U: np.ndarray,
        gy0_U: np.ndarray,
        gx0_U: np.ndarray,
        tile: int = 8,
    ) -> np.ndarray:
        out = np.zeros(len(gz_U), dtype=np.bool_)
        regions: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
        indices: list[int] = []
        for i in range(len(gz_U)):
            z, y0, x0 = int(gz_U[i]), int(gy0_U[i]), int(gx0_U[i])
            if z < 0 or z >= self.shape[0]:
                continue
            ya, yb = max(y0, 0), min(y0 + tile, self.shape[1])
            xa, xb = max(x0, 0), min(x0 + tile, self.shape[2])
            if yb <= ya or xb <= xa:
                continue
            regions.append(((z, ya, xa), (1, yb - ya, xb - xa)))
            indices.append(i)
        if regions:
            for i, arr in zip(indices, self.read_regions(regions), strict=True):
                out[i] = bool(arr.any())
        return out

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        with self._cache_lock:
            self._mem_cache.clear()
            self._mem_cache_bytes = 0
        pool = getattr(self, "_pool", None)
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        http = getattr(self, "_http", None)
        if http is not None:
            try:
                http.clear()
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class RemoteZarrRoot:
    """Lazy HTTP Zarr root supporting pyramid groups and single-array roots."""

    def __init__(
        self,
        url: str,
        *,
        cache_dir: str | Path | None = None,
        cache_max_gb: float | None = 50.0,
        timeout: float = 90.0,
        threads: int | None = None,
    ) -> None:
        if cache_max_gb is not None and cache_max_gb <= 0:
            raise ValueError("cache_max_gb must be positive or None")
        self.source = normalized_source_path(url)
        if not self.source.startswith(("http://", "https://")):
            raise ValueError(f"remote HTTP(S) Zarr URL required, got {self.source!r}")
        self._kwargs = {
            "cache_dir": cache_dir,
            "cache_max_gb": cache_max_gb,
            "timeout": timeout,
            "threads": threads,
        }
        self._single_array: RemoteZarrVolume | None = None
        self._children: dict[str, RemoteZarrVolume] = {}
        # Probe root .zarray: single-array roots have it at the URL root; pyramid
        # groups do not and expose /0, /1, ... instead. Only a 404 means group;
        # codec/quota/5xx errors must propagate.
        try:
            self._single_array = RemoteZarrVolume(self.source, "", **self._kwargs)
        except Exception as exc:
            status = getattr(exc, "code", None)
            is_root_404 = status == 404 or (
                isinstance(exc, RuntimeError) and "HTTP 404" in str(exc)
            )
            if not is_root_404:
                raise
            self._single_array = None

    def __getitem__(self, resolution: int | str) -> RemoteZarrVolume:
        text = _resolution_text(resolution)
        if self._single_array is not None:
            if text in {"", "0"}:
                return self._single_array
            raise FileNotFoundError(f"{self.source.rstrip('/')}/{text}")
        if text not in self._children:
            self._children[text] = RemoteZarrVolume(self.source, text, **self._kwargs)
        return self._children[text]

    def close(self) -> None:
        if self._single_array is not None:
            self._single_array.close()
            self._single_array = None
        for child in list(self._children.values()):
            child.close()
        self._children.clear()


def open_volume_root(
    path: str | Path,
    auth_json_path: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
    cache_max_gb: float | None = 50.0,
    timeout: float = 90.0,
    threads: int | None = None,
) -> RemoteZarrRoot:
    """Open a remote Zarr root (lazy pyramid levels or single-array root)."""
    if auth_json_path is not None:
        raise NotImplementedError("auth_json_path is not supported by the remote HTTP Zarr reader")
    text = str(path)
    if "://" not in text:
        raise ValueError(f"only remote HTTP(S) Zarr volumes are supported in the smoke vendor: {text!r}")
    return RemoteZarrRoot(
        text,
        cache_dir=cache_dir,
        cache_max_gb=cache_max_gb,
        timeout=timeout,
        threads=threads,
    )


def select_volume_level(
    root: Any,
    resolution: int | str,
    *,
    source: str,
    root_array_is_requested_level: bool = False,
) -> Any:
    if root_array_is_requested_level:
        single = getattr(root, "_single_array", None)
        if single is not None:
            return single
        if hasattr(root, "shape"):
            return root
    if hasattr(root, "shape"):
        if _resolution_text(resolution) in {"", "0"}:
            return root
        raise FileNotFoundError(f"{source.rstrip('/')}/{resolution} (single-array root has no pyramid level)")
    try:
        return root[_resolution_text(resolution)]
    except (KeyError, FileNotFoundError) as exc:
        raise FileNotFoundError(f"{source.rstrip('/')}/{resolution}") from exc


def open_volume(
    path: str | Path,
    resolution: int | str,
    auth_json_path: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
    cache_max_gb: float | None = 50.0,
    timeout: float = 90.0,
    threads: int | None = None,
    root_array_is_requested_level: bool = False,
) -> RemoteZarrVolume:
    """Open one HTTP Zarr pyramid level (0..N) or a root-level array."""
    if auth_json_path is not None:
        raise NotImplementedError("auth_json_path is not supported by the remote HTTP Zarr reader")
    text = normalized_source_path(path)
    if not text.startswith(("http://", "https://")):
        raise ValueError(f"only remote HTTP(S) Zarr volumes are supported in the smoke vendor: {text!r}")
    requested_resolution: int | str = "" if root_array_is_requested_level else _resolution_text(resolution)
    return RemoteZarrVolume(
        text,
        requested_resolution,
        cache_dir=cache_dir,
        cache_max_gb=cache_max_gb,
        timeout=timeout,
        threads=threads,
    )


class CroppedVolumeView:
    """Strict intra-crop view: outside voxels are zero padding and are never read."""

    def __init__(self, parent: Any, bbox_zyx: tuple[int, int, int, int, int, int]) -> None:
        z0, y0, x0, z1, y1, x1 = (int(v) for v in bbox_zyx)
        if min(z1 - z0, y1 - y0, x1 - x0) <= 0:
            raise ValueError(f"crop bbox must be positive along all axes: {bbox_zyx}")
        if hasattr(parent, "shape"):
            parent_shape = tuple(int(v) for v in parent.shape[:3])
            if not (0 <= z0 < z1 <= parent_shape[0] and 0 <= y0 < y1 <= parent_shape[1] and 0 <= x0 < x1 <= parent_shape[2]):
                raise ValueError(
                    f"crop bbox {bbox_zyx} must lie inside parent shape {parent_shape}"
                )
        self.parent = parent
        self.origin_zyx = (z0, y0, x0)
        self.shape = (z1 - z0, y1 - y0, x1 - x0)
        self.full_shape = self.shape
        self.dtype = np.dtype(parent.dtype)
        self.fill_value = 0
        self.chunks = getattr(parent, "chunks", self.shape)
        self.spacing_um = getattr(parent, "spacing_um", None)

    def read_regions(
        self,
        regions: list[tuple[tuple[int, int, int], tuple[int, int, int]]],
        *,
        out: list[np.ndarray] | None = None,
    ) -> list[np.ndarray]:
        if out is None:
            outputs = [
                np.zeros(tuple(int(v) for v in size_3), dtype=self.dtype)
                for _, size_3 in regions
            ]
        else:
            outputs = out
            if len(outputs) != len(regions):
                raise ValueError("out must match regions length")
        parent_regions: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
        parent_tmps: list[np.ndarray] = []
        destinations: list[tuple[np.ndarray, tuple[slice, slice, slice]]] = []
        for idx, ((start_3, size_3), dst) in enumerate(zip(regions, outputs, strict=True)):
            z0, y0, x0 = (int(v) for v in start_3)
            dz, dy, dx = (int(v) for v in size_3)
            if dz < 0 or dy < 0 or dx < 0:
                raise ValueError(f"region size must be non-negative: {size_3}")
            if dst.shape != (dz, dy, dx):
                raise ValueError(f"out[{idx}] shape {dst.shape} does not match region {(dz, dy, dx)}")
            if dst.dtype != self.dtype:
                raise ValueError(f"out[{idx}] dtype {dst.dtype} does not match volume dtype {self.dtype}")
            dst.fill(0)
            lz0, ly0, lx0 = max(z0, 0), max(y0, 0), max(x0, 0)
            lz1, ly1, lx1 = min(z0 + dz, self.shape[0]), min(y0 + dy, self.shape[1]), min(x0 + dx, self.shape[2])
            if lz1 <= lz0 or ly1 <= ly0 or lx1 <= lx0:
                continue
            size_read = (lz1 - lz0, ly1 - ly0, lx1 - lx0)
            global_start = (
                self.origin_zyx[0] + lz0,
                self.origin_zyx[1] + ly0,
                self.origin_zyx[2] + lx0,
            )
            tmp = np.empty(size_read, dtype=self.dtype)
            parent_regions.append((global_start, size_read))
            parent_tmps.append(tmp)
            destinations.append((
                dst,
                (
                    slice(lz0 - z0, lz1 - z0),
                    slice(ly0 - y0, ly1 - y0),
                    slice(lx0 - x0, lx1 - x0),
                ),
            ))
        if parent_regions:
            if hasattr(self.parent, "read_regions"):
                self.parent.read_regions(parent_regions, out=parent_tmps)
            else:
                for (global_start, size_read), tmp in zip(parent_regions, parent_tmps, strict=True):
                    z_g, y_g, x_g = global_start
                    sz, sy, sx = size_read
                    tmp[...] = np.asarray(
                        self.parent[
                            slice(z_g, z_g + sz),
                            slice(y_g, y_g + sy),
                            slice(x_g, x_g + sx),
                        ]
                    )
            for tmp, (dst, dest_slices) in zip(parent_tmps, destinations, strict=True):
                dst[dest_slices] = tmp
        return outputs

    def read_bbox_into(self, bbox: tuple[int, int, int, int, int, int], out_DHW: np.ndarray) -> None:
        z0, y0, x0, z1, y1, x1 = (int(v) for v in bbox)
        if out_DHW.shape != (z1 - z0, y1 - y0, x1 - x0):
            raise ValueError(f"out shape {out_DHW.shape} does not match bbox {(z1 - z0, y1 - y0, x1 - x0)}")
        self.read_regions([((z0, y0, x0), (z1 - z0, y1 - y0, x1 - x0))], out=[out_DHW])

    def __getitem__(self, selection: tuple[slice, slice, slice]) -> np.ndarray:
        if not isinstance(selection, tuple) or len(selection) != 3:
            raise TypeError("expected a 3-tuple of slices")
        bounds = []
        for axis, sl in enumerate(selection):
            if not isinstance(sl, slice):
                raise ValueError("only unit-step slices are supported")
            start, stop, step = sl.indices(self.shape[axis])
            if step != 1:
                raise ValueError("only unit-step slices are supported")
            bounds.append((start, stop))
        (z0, z1), (y0, y1), (x0, x1) = bounds
        out = np.zeros((max(0, z1 - z0), max(0, y1 - y0), max(0, x1 - x0)), dtype=self.dtype)
        if z1 > z0 and y1 > y0 and x1 > x0:
            self.read_bbox_into((z0, y0, x0, z1, y1, x1), out)
        return out

    def read_voxels(self, gz_K: np.ndarray, gy_K: np.ndarray, gx_K: np.ndarray) -> np.ndarray:
        gz = np.asarray(gz_K, dtype=np.int64)
        gy = np.asarray(gy_K, dtype=np.int64)
        gx = np.asarray(gx_K, dtype=np.int64)
        out = np.zeros(len(gz), dtype=self.dtype)
        inb = (
            (gz >= 0) & (gz < self.shape[0])
            & (gy >= 0) & (gy < self.shape[1])
            & (gx >= 0) & (gx < self.shape[2])
        )
        if inb.any():
            idx = np.flatnonzero(inb)
            gz_g = gz[idx] + self.origin_zyx[0]
            gy_g = gy[idx] + self.origin_zyx[1]
            gx_g = gx[idx] + self.origin_zyx[2]
            if hasattr(self.parent, "read_voxels"):
                out[idx] = self.parent.read_voxels(gz_g, gy_g, gx_g)
            else:
                out[idx] = np.array(
                    [self.parent[int(z), int(y), int(x)] for z, y, x in zip(gz_g, gy_g, gx_g, strict=True)],
                    dtype=self.dtype,
                )
        return out

    def tiles_nonzero(
        self,
        gz_U: np.ndarray,
        gy0_U: np.ndarray,
        gx0_U: np.ndarray,
        tile: int = 8,
    ) -> np.ndarray:
        out = np.zeros(len(gz_U), dtype=np.bool_)
        regions: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
        indices: list[int] = []
        for i in range(len(gz_U)):
            z, y0, x0 = int(gz_U[i]), int(gy0_U[i]), int(gx0_U[i])
            if z < 0 or z >= self.shape[0]:
                continue
            ya, yb = max(y0, 0), min(y0 + tile, self.shape[1])
            xa, xb = max(x0, 0), min(x0 + tile, self.shape[2])
            if yb <= ya or xb <= xa:
                continue
            regions.append(((z, ya, xa), (1, yb - ya, xb - xa)))
            indices.append(i)
        if regions:
            for i, arr in zip(indices, self.read_regions(regions), strict=True):
                out[i] = bool(arr.any())
        return out

    def close(self) -> None:
        return None


def _padded_bbox(volume, bbox_zyx, fill_value):
    z0, y0, x0, z1, y1, x1 = (int(value) for value in bbox_zyx)
    expected_shape = z1 - z0, y1 - y0, x1 - x0
    if any(size <= 0 for size in expected_shape):
        raise ValueError(f"bbox must define a positive crop, got {bbox_zyx!r}")
    shape = tuple(int(value) for value in volume.shape[:3])
    starts = max(0, z0), max(0, y0), max(0, x0)
    stops = min(shape[0], z1), min(shape[1], y1), min(shape[2], x1)
    output = np.full(expected_shape, fill_value, dtype=np.dtype(volume.dtype))
    if any(stop <= start for start, stop in zip(starts, stops)):
        return output, None, None
    size = tuple(stop - start for start, stop in zip(starts, stops))
    destination_starts = starts[0] - z0, starts[1] - y0, starts[2] - x0
    destination = tuple(
        slice(start, start + length)
        for start, length in zip(destination_starts, size)
    )
    return output, destination, (starts, size)


def read_bbox_with_padding(
    volume: Any,
    bbox_zyx: tuple[int, int, int, int, int, int],
    *,
    fill_value: int | float = 0,
) -> tuple[np.ndarray, tuple[slice, slice, slice] | None]:
    """Read a positive ZYX bbox, padding only outside the array bounds."""
    output, destination, region = _padded_bbox(volume, bbox_zyx, fill_value)
    if region is not None:
        start, size = region
        selection = tuple(slice(a, a + n) for a, n in zip(start, size))
        output[destination] = np.asarray(volume[selection])
    return output, destination


def read_bboxes_with_padding(volume, bboxes_zyx, *, fill_value=0):
    """Read padded crops together through the batch read_regions API."""
    plans = [_padded_bbox(volume, bbox, fill_value) for bbox in bboxes_zyx]
    regions = [region for _, _, region in plans if region is not None]
    outputs = [
        output[destination] for output, destination, region in plans
        if region is not None
    ]
    if regions:
        volume.read_regions(regions, out=outputs)
    return [(output, destination) for output, destination, _ in plans]
