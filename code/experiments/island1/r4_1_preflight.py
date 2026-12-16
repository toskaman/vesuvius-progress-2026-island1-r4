#!/usr/bin/env python3
"""CPU-only preflight for the prepared R4.1 run (seed + grown rows).

This script never imports torch, never opens CUDA, never opens a CT volume,
and never calls the holdout evaluator. It verifies the frozen split, the label
metadata for PHerc1667 only, the R4.0 3-seed validation gate, process/GPU
idleness, RAM/disk margins, and the R4.1 script contract. Any failure is
recorded in the JSON report; with --require-ready it exits non-zero so the
pipeline cannot start accidentally.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import pyarrow.compute as pc
import pyarrow.parquet as pq
import psutil

import split_guard
from r4_1_probe_contract import probe_contract_sha256

EXPECTED = {
    "split_sha256": "5cc98c0de7af76fcb113c55344efd0d8273d3af345ecf56e1a9bb782e866ca3f",
    "labels_sha256": "098b0d98e6b652981e8cdae2795c5b75bc110f7a241aed88d0797204790b4a35",
    "train_seed": {"rows": 5081, "points": 776978, "unique_ids": 3045,
                   "labels": {"air": 154, "ink": 1738, "no_ink": 2466, "verso": 156, "verso_fibre": 567}},
    "train_grown": {"rows": 6076, "points": 103618928, "unique_ids": 6076,
                    "labels": {"ink": 1000, "no_ink": 1104, "verso": 3421, "verso_fibre": 551}},
    "train_total": {"rows": 11157, "points": 104395906, "unique_ids": 9121},
    "validation": {"rows": 1119, "points": 158385, "unique_ids": 687,
                   "labels": {"air": 28, "ink": 356, "no_ink": 515, "verso": 41, "verso_fibre": 179}},
    "validation_tiles": 1891,
    "validation_patch_side": 128,
    "validation_bootstrap_draws": 1000,
    "validation_block_side_vox": 1043,
    "validation_bootstrap_seed": 13,
    "seeds": [13, 27, 42],
    "updates": 2000,
}
ESTIMATE_BYTES_PER_POINT = 96
ESTIMATE_FIXED_OVERHEAD_GB = 4.0
MEMORY_PROBE_SCHEMA = "r4-1-memory-probe-v1"
MEMORY_PROBE_MARGIN = 1.25
EXPECTED_PROBE_LOADED = {
    "total_points": 105592067,
    "human_points": 1976275,
    "grown_points": 103615792,
    "ink_points": 35494356,
    "cells_class": "CompactCellIndex",
    "compact_cell_keys": 105592067,
    "probe_queries": 40,
    "probe_queries_hit": 40,
}
DEFAULT_ROOT = Path("G:/Papyrus/data/cycle4/r4_1")
DEFAULT_R4_0_ROOT = Path("G:/Papyrus/data/cycle4/r4_0")
EXP_DIR = Path(__file__).resolve().parent


def check(checks: list[dict[str, Any]], name: str, ok: bool, detail: Any) -> None:
    checks.append({"name": name, "ok": bool(ok), "detail": detail})


def labels_metadata() -> dict[str, Any]:
    """Read only small metadata columns (no points_zyx, no volume, no model)."""
    pf = pq.ParquetFile(split_guard.LABELS_PATH, memory_map=True, pre_buffer=False)
    scrolls = sorted(str(v) for v in pc.unique(pf.read(columns=["scroll"]).column("scroll")).to_pylist())
    table = pf.read(columns=["scroll", "grown", "scribble_id", "label"])
    table = table.filter(pc.equal(table["scroll"], "PHerc1667"))
    rows = table.to_pylist()
    del table
    return {"scrolls_in_label_file": scrolls, "rows": rows}


def pherc1667_labels_check() -> tuple[bool, dict[str, Any]]:
    try:
        info = split_guard.verify_pherc1667_labels()
        return True, info
    except Exception as exc:  # noqa: BLE001
        return False, {"error": repr(exc), "path": str(split_guard.PHERC1667_LABELS_PATH)}


def summarize_rows(rows: list[dict[str, Any]], *, scroll: str, grown: bool, ids: set[str] | None = None) -> dict[str, Any]:
    selected = [r for r in rows if str(r["scroll"]) == scroll and bool(r["grown"]) is grown and (ids is None or str(r["scribble_id"]) in ids)]
    labels: dict[str, int] = {}
    for r in selected:
        key = str(r["label"])
        labels[key] = labels.get(key, 0) + 1
    return {
        "rows": len(selected),
        "unique_ids": len({str(r["scribble_id"]) for r in selected}),
        "labels": dict(sorted(labels.items())),
    }


def ps_query(script: str, timeout: int = 25) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", script],
            capture_output=True, text=True, timeout=timeout, check=False,
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"powershell_exception: {exc!r}"
    if completed.returncode != 0:
        return False, f"powershell_rc={completed.returncode}: {completed.stderr.strip()[:300]}"
    return True, completed.stdout.strip()


def own_process_pids() -> set[int]:
    own = {os.getpid()}
    try:
        proc = psutil.Process(os.getpid())
        own.update(int(parent.pid) for parent in proc.parents())
    except Exception:  # noqa: BLE001
        pass
    return own


def filter_process_lines(lines: list[str], own_pids: set[int]) -> list[str]:
    busy: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        pid_text = stripped.split("|", 1)[0].strip()
        if pid_text.isdigit() and int(pid_text) in own_pids:
            continue
        busy.append(stripped)
    return busy


def process_check() -> tuple[bool, list[str]]:
    ps = (
        "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match "
        "'train_r4_3d\\.py|run_r4_pipeline\\.sh|run_r4_1_pipeline\\.sh|r4_eval\\.py|post_r4_0\\.sh|r4_sensitivity_eval\\.py|r4_1_memory_probe\\.py|make_pherc1667_labels\\.py' } | "
        "ForEach-Object { \"$($_.ProcessId)|$($_.CommandLine)\" }"
    )
    ok, out = ps_query(ps)
    if not ok:
        return False, [out]
    busy = filter_process_lines(out.splitlines(), own_process_pids())
    return True, busy


def gpu_check() -> tuple[bool, str, list[str]]:
    """Desktop GPU apps are allowed; python compute apps or low free GPU memory block."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return False, "nvidia-smi not found", []
    try:
        completed = subprocess.run(
            [exe, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15, check=False,
        )
        mem = subprocess.run(
            [exe, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=False,
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"nvidia_smi_exception: {exc!r}", []
    if completed.returncode != 0 or mem.returncode != 0:
        return False, f"nvidia_smi_rc apps={completed.returncode} mem={mem.returncode}: {completed.stderr.strip()[:200]}", []
    lines = [ln.strip() for ln in completed.stdout.splitlines() if ln.strip()]
    busy: list[str] = []
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        name = parts[1].lower() if len(parts) > 1 else ""
        used_mb = None
        if len(parts) > 2:
            try:
                used_mb = float(parts[2].replace("MiB", "").replace("MB", "").strip())
            except ValueError:
                used_mb = None
        if "python" in name or "torch" in name or "cuda" in name or (used_mb is not None and used_mb >= 512.0):
            busy.append(line)
    mem_used = mem_total = gpu_free_mb = None
    try:
        used_txt, total_txt = [p.strip() for p in mem.stdout.strip().splitlines()[-1].split(",")]
        mem_used, mem_total = float(used_txt), float(total_txt)
        gpu_free_mb = mem_total - mem_used
        if gpu_free_mb < 4096.0:
            busy.append(
                f"gpu_memory_free_mb={gpu_free_mb:.0f}<4096 (used={mem_used:.0f}, total={mem_total:.0f})"
            )
    except Exception as exc:  # noqa: BLE001
        return False, f"nvidia_smi_memory_parse: {exc!r} raw={mem.stdout.strip()[:200]}", busy
    detail = (
        f"compute_apps={len(lines)}, gpu_mem_used_mb={mem_used}, "
        f"gpu_mem_total_mb={mem_total}, gpu_mem_free_mb={gpu_free_mb}"
    )
    return True, detail, busy


def memory_check() -> tuple[bool, dict[str, Any]]:
    ps = (
        "$os=Get-CimInstance Win32_OperatingSystem; "
        "\"$($os.FreePhysicalMemory)|$($os.TotalVisibleMemorySize)|$($os.FreeVirtualMemory)|$($os.TotalVirtualMemorySize)\""
    )
    ok, out = ps_query(ps)
    if not ok:
        return False, {"error": out}
    try:
        free_kb, total_kb, free_virt_kb, total_virt_kb = (int(v) for v in out.splitlines()[-1].strip().split("|"))
    except Exception as exc:  # noqa: BLE001
        return False, {"error": f"parse: {exc!r}", "raw": out}
    try:
        available_physical_gb = round(psutil.virtual_memory().available / 1e9, 3)
    except Exception as exc:  # noqa: BLE001
        return False, {"error": f"psutil_available: {exc!r}", "raw": out}
    return True, {
        "free_physical_gb": round(free_kb * 1024 / 1e9, 3),
        "available_physical_gb": available_physical_gb,
        "total_physical_gb": round(total_kb * 1024 / 1e9, 3),
        "free_virtual_gb": round(free_virt_kb * 1024 / 1e9, 3),
        "total_virtual_gb": round(total_virt_kb * 1024 / 1e9, 3),
        "unit": "GB_decimal_1e9_bytes",
    }


def r4_0_gate(root: Path) -> tuple[bool, list[str], dict[str, Any]]:
    errors: list[str] = []
    info: dict[str, Any] = {"root": str(root)}
    status_path = root / "pipeline_status.txt"
    status = status_path.read_text(encoding="utf-8", errors="replace").strip() if status_path.is_file() else "MISSING"
    info["pipeline_status"] = status
    if not status.startswith("PIPELINE_DONE"):
        errors.append(f"R4.0 pipeline_status is {status!r}, not PIPELINE_DONE")
    per_seed: dict[str, Any] = {}
    for seed in EXPECTED["seeds"]:
        d = root / f"seed_{seed}"
        m_path, v_path = d / "r4_metrics.json", d / "validation_eval.json"
        seed_info: dict[str, Any] = {"metrics": str(m_path), "validation": str(v_path)}
        per_seed[str(seed)] = seed_info
        if not m_path.is_file() or not v_path.is_file():
            errors.append(f"seed {seed}: missing metrics or validation file")
            continue
        try:
            m = json.loads(m_path.read_text(encoding="utf-8"))
            v = json.loads(v_path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"seed {seed}: invalid JSON ({exc})")
            continue
        sr = m.get("split_report") or {}
        seed_errors: list[str] = []
        if m.get("mode") != "r4.0":
            seed_errors.append(f"mode={m.get('mode')!r}")
        if m.get("status") != "R4_VALIDATION_PASS":
            seed_errors.append(f"metrics_status={m.get('status')!r}")
        if m.get("vram_pass") is not True:
            seed_errors.append("vram_pass is not true")
        if int(m.get("updates", -1)) != EXPECTED["updates"]:
            seed_errors.append(f"updates={m.get('updates')!r}")
        if sr.get("pherc0139_in_train_or_val") is not False or sr.get("paris4_in_train_or_val") is not False:
            seed_errors.append("split_report forbidden scroll guard failed")
        if sorted(sr.get("train", {}).get("scrolls", [])) != ["PHerc1667"]:
            seed_errors.append(f"train scrolls={sr.get('train', {}).get('scrolls')!r}")
        if sorted(sr.get("validation", {}).get("scrolls", [])) != ["PHerc1667"]:
            seed_errors.append(f"val scrolls={sr.get('validation', {}).get('scrolls')!r}")
        if sr.get("split_sha256") != EXPECTED["split_sha256"]:
            seed_errors.append("split_sha256 mismatch")
        if sr.get("labels_sha256") != EXPECTED["labels_sha256"]:
            seed_errors.append("labels_sha256 mismatch")
        if sr.get("train", {}).get("rows") != EXPECTED["train_seed"]["rows"]:
            seed_errors.append(f"train rows={sr.get('train', {}).get('rows')!r} (expected R4.0 seed-only 5081)")
        if sr.get("train", {}).get("points") != EXPECTED["train_seed"]["points"]:
            seed_errors.append("train points mismatch for R4.0 seed-only")
        if sr.get("validation", {}).get("rows") != EXPECTED["validation"]["rows"] or sr.get("validation", {}).get("points") != EXPECTED["validation"]["points"]:
            seed_errors.append("validation rows/points mismatch")
        if v.get("status") != "EVAL_PASS":
            seed_errors.append(f"validation_status={v.get('status')!r}")
        if v.get("partition") != "validation" or v.get("scroll") != "PHerc1667" or v.get("seed_only") is not True:
            seed_errors.append("validation is not PHerc1667 seed-only internal validation")
        if v.get("partial") is not False:
            seed_errors.append("validation partial")
        if int(v.get("tiles_evaluated", -1)) != EXPECTED["validation_tiles"] or int(v.get("tiles_total", -1)) != EXPECTED["validation_tiles"]:
            seed_errors.append(f"tiles={v.get('tiles_evaluated')}/{v.get('tiles_total')}")
        if int(v.get("points_scored", -1)) != EXPECTED["validation"]["points"] or int(v.get("points_total", -1)) != EXPECTED["validation"]["points"]:
            seed_errors.append("validation points mismatch")
        if int(v.get("patch_side_vox", -1)) != EXPECTED["validation_patch_side"]:
            seed_errors.append(f"patch_side_vox={v.get('patch_side_vox')!r}")
        bb = v.get("block_bootstrap") or {}
        if int(bb.get("draws", -1)) != EXPECTED["validation_bootstrap_draws"]:
            seed_errors.append(f"bootstrap draws={bb.get('draws')!r}")
        if int(bb.get("seed", -1)) != EXPECTED["validation_bootstrap_seed"]:
            seed_errors.append(f"bootstrap seed={bb.get('seed')!r}")
        if int(bb.get("block_side_vox", -1)) != EXPECTED["validation_block_side_vox"]:
            seed_errors.append(f"bootstrap block_side_vox={bb.get('block_side_vox')!r}")
        metrics = v.get("metrics") or {}
        for key in ("average_precision", "best_f0_5", "f0_5_at_0_5"):
            if not isinstance(metrics.get(key), (int, float)) or not math.isfinite(float(metrics[key])):
                seed_errors.append(f"non-finite metric {key}")
        seed_info["errors"] = seed_errors
        if seed_errors:
            errors.append(f"seed {seed}: " + "; ".join(seed_errors))
    summary_path = root / "r4_0_3seed_summary.json"
    summary_status = None
    if summary_path.is_file():
        try:
            s = json.loads(summary_path.read_text(encoding="utf-8"))
            summary_status = s.get("status")
            if s.get("status") != "COMPLETE_3SEED" or s.get("complete") is not True:
                errors.append(f"R4.0 summary status={s.get('status')!r}")
            if s.get("errors"):
                errors.append("R4.0 summary has errors")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"R4.0 summary invalid JSON: {exc}")
    else:
        errors.append("R4.0 summary r4_0_3seed_summary.json missing")
    info["per_seed"] = per_seed
    info["summary_status"] = summary_status
    return len(errors) == 0, errors, info


def memory_probe_check(root: Path) -> tuple[bool, dict[str, Any]]:
    probe_path = root / "memory_probe.json"
    info: dict[str, Any] = {"path": str(probe_path)}
    if not probe_path.is_file():
        info["error"] = "memory_probe.json missing"
        return False, info
    try:
        report = json.loads(probe_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"invalid JSON: {exc!r}"
        return False, info
    current_contract = probe_contract_sha256()
    loaded_raw = report.get("loaded")
    loaded_is_dict = isinstance(loaded_raw, dict)
    loaded = loaded_raw if loaded_is_dict else {}
    measured_peak_gb = report.get("measured_peak_gb")
    measured_peak_rss_gb = report.get("measured_peak_rss_gb")
    measured_peak_commit_gb = report.get("measured_peak_commit_gb")
    finite_peak = (
        isinstance(measured_peak_gb, (int, float))
        and math.isfinite(float(measured_peak_gb))
        and float(measured_peak_gb) > 0.0
        and isinstance(measured_peak_rss_gb, (int, float))
        and math.isfinite(float(measured_peak_rss_gb))
        and float(measured_peak_rss_gb) > 0.0
        and isinstance(measured_peak_commit_gb, (int, float))
        and math.isfinite(float(measured_peak_commit_gb))
        and float(measured_peak_commit_gb) > 0.0
    )
    loaded_ok = loaded_is_dict and all(loaded.get(k) == v for k, v in EXPECTED_PROBE_LOADED.items())
    derived = report.get("pherc1667_labels") if isinstance(report.get("pherc1667_labels"), dict) else {}
    checks = {
        "schema": report.get("schema") == MEMORY_PROBE_SCHEMA,
        "status": report.get("status") == "R4_1_MEMORY_PROBE_PASS",
        "contract_sha256": report.get("contract_sha256") == current_contract,
        "gpu_used_false": report.get("gpu_used") is False,
        "pherc0139_false": report.get("pherc0139_evaluated") is False,
        "holdout_false": report.get("holdout_opened") is False,
        "volume_false": report.get("volume_opened") is False,
        "finite_peak": finite_peak,
        "loaded_is_dict": loaded_is_dict,
        "loaded_counts": loaded_ok,
        "train_points_source": report.get("train_points_source") == "pherc1667_only_derived",
        "source_labels_sha256": report.get("source_labels_sha256") == split_guard.EXPECTED_LABELS_SHA256,
        "derived_labels_sha256": derived.get("sha256") == split_guard.EXPECTED_PHERC1667_LABELS_SHA256,
        "derived_labels_scrolls": derived.get("scrolls") == ["PHerc1667"],
    }
    info.update({
        "current_contract_sha256": current_contract,
        "probe_contract_sha256": report.get("contract_sha256"),
        "probe_status": report.get("status"),
        "timestamp_utc": report.get("timestamp_utc"),
        "measured_peak_gb": measured_peak_gb,
        "measured_peak_rss_gb": measured_peak_rss_gb,
        "measured_peak_commit_gb": measured_peak_commit_gb,
        "elapsed_seconds": report.get("elapsed_seconds"),
        "train_points_source": report.get("train_points_source"),
        "pherc1667_labels": derived,
        "loaded": loaded,
        "checks": checks,
    })
    return all(checks.values()), info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--r4-0-root", type=Path, default=DEFAULT_R4_0_ROOT)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--min-free-ram-gb", type=float, default=8.0)
    parser.add_argument("--min-free-disk-gb", type=float, default=40.0)
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.expanduser().resolve()
    r4_0_root = args.r4_0_root.expanduser().resolve()
    out_path = (args.out.expanduser() if args.out else root / "preflight.json").resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    checks: list[dict[str, Any]] = []
    split: dict[str, Any] | None = None
    split_error: str | None = None
    try:
        split = split_guard.load_split(split_guard.SPLIT_PATH, labels_path=split_guard.LABELS_PATH, verify_hashes=True)
    except Exception as exc:  # noqa: BLE001
        split_error = repr(exc)
    check(checks, "split_contract", split is not None, split_error or {
        "split_sha256": split_guard.EXPECTED_SPLIT_SHA256,
        "labels_sha256": split_guard.EXPECTED_LABELS_SHA256,
        "zero_paris4_policy": split.get("zero_paris4_policy") if split else None,
        "frozen": split.get("frozen") if split else None,
    })

    counts_ok = False
    counts_detail: dict[str, Any] = {}
    if split is not None:
        parts = split["partitions"]
        seed_ids = set(parts["train"]["seed"]["scribble_ids"])
        grown_ids = set(parts["train"]["grown"]["scribble_ids"])
        val_ids = set(parts["validation"]["scribble_ids"])
        holdout_ids = set(parts["holdout_test"]["scribble_ids"])
        counts_detail = {
            "train_seed": parts["train"]["seed"]["summary"],
            "train_grown": parts["train"]["grown"]["summary"],
            "train_total": parts["train"]["summary"],
            "validation": parts["validation"]["summary"],
            "disjoint": not (seed_ids & grown_ids or (seed_ids | grown_ids) & val_ids or (seed_ids | grown_ids | val_ids) & holdout_ids),
            "holdout_role": parts["holdout_test"].get("role"),
            "holdout_ids": len(holdout_ids),
            "holdout_evaluated": False,
        }
        expected_ok = (
            parts["train"]["seed"]["summary"]["rows"] == EXPECTED["train_seed"]["rows"]
            and parts["train"]["seed"]["summary"]["points"] == EXPECTED["train_seed"]["points"]
            and parts["train"]["seed"]["summary"]["unique_ids"] == EXPECTED["train_seed"]["unique_ids"]
            and parts["train"]["seed"]["summary"]["row_labels"] == EXPECTED["train_seed"]["labels"]
            and parts["train"]["grown"]["summary"]["rows"] == EXPECTED["train_grown"]["rows"]
            and parts["train"]["grown"]["summary"]["points"] == EXPECTED["train_grown"]["points"]
            and parts["train"]["grown"]["summary"]["unique_ids"] == EXPECTED["train_grown"]["unique_ids"]
            and parts["train"]["grown"]["summary"]["row_labels"] == EXPECTED["train_grown"]["labels"]
            and parts["train"]["summary"]["rows"] == EXPECTED["train_total"]["rows"]
            and parts["train"]["summary"]["points"] == EXPECTED["train_total"]["points"]
            and parts["train"]["summary"]["unique_ids"] == EXPECTED["train_total"]["unique_ids"]
            and parts["validation"]["summary"]["rows"] == EXPECTED["validation"]["rows"]
            and parts["validation"]["summary"]["points"] == EXPECTED["validation"]["points"]
            and parts["validation"]["summary"]["unique_ids"] == EXPECTED["validation"]["unique_ids"]
            and parts["validation"]["summary"]["row_labels"] == EXPECTED["validation"]["labels"]
            and counts_detail["disjoint"]
            and parts["holdout_test"].get("role") == "final_test_seed_only_read_only"
        )
        counts_ok = bool(expected_ok)
        counts_detail["expected_match"] = counts_ok
    check(checks, "frozen_counts", counts_ok, counts_detail)

    meta_ok = False
    meta_detail: dict[str, Any] = {}
    if split is not None:
        try:
            meta = labels_metadata()
            rows = meta["rows"]
            parts = split["partitions"]
            seed_ids = {str(v) for v in parts["train"]["seed"]["scribble_ids"]}
            grown_ids = {str(v) for v in parts["train"]["grown"]["scribble_ids"]}
            val_ids = {str(v) for v in parts["validation"]["scribble_ids"]}
            holdout_ids = {str(v) for v in parts["holdout_test"]["scribble_ids"]}
            seed_actual = summarize_rows(rows, scroll="PHerc1667", grown=False, ids=seed_ids)
            grown_actual = summarize_rows(rows, scroll="PHerc1667", grown=True, ids=grown_ids)
            val_actual = summarize_rows(rows, scroll="PHerc1667", grown=False, ids=val_ids)
            no_holdout_in_seed_grown = not ((seed_ids | grown_ids) & holdout_ids)
            no_pherc0139_in_train_val_ids = all(not str(v).startswith("scribble:PHerc0139") for v in (seed_ids | grown_ids | val_ids))
            meta_detail = {
                "label_file_scrolls_seen": meta["scrolls_in_label_file"],
                "seed_actual": seed_actual,
                "grown_actual": grown_actual,
                "validation_actual": val_actual,
                "no_holdout_ids_in_train_val": no_holdout_in_seed_grown,
                "no_pherc0139_prefixed_ids_in_train_val": no_pherc0139_in_train_val_ids,
                "points_zyx_loaded": False,
            }
            meta_ok = (
                "PHerc1667" in meta["scrolls_in_label_file"]
                and "PHercParis4" not in meta["scrolls_in_label_file"]
                and seed_actual == {k: EXPECTED["train_seed"][k] for k in ("rows", "unique_ids", "labels")}
                and grown_actual == {k: EXPECTED["train_grown"][k] for k in ("rows", "unique_ids", "labels")}
                and val_actual == {k: EXPECTED["validation"][k] for k in ("rows", "unique_ids", "labels")}
                and no_holdout_in_seed_grown
                and no_pherc0139_in_train_val_ids
            )
            del rows
        except Exception as exc:  # noqa: BLE001
            meta_detail = {"error": repr(exc)}
    check(checks, "labels_metadata", meta_ok, meta_detail)

    derived_ok, derived_info = pherc1667_labels_check()
    check(checks, "pherc1667_labels_derived", derived_ok, derived_info)

    gate_ok, gate_errors, gate_info = r4_0_gate(r4_0_root)
    check(checks, "r4_0_gate_3seed_complete", gate_ok, {"errors": gate_errors, **gate_info})

    probe_ok, probe_info = memory_probe_check(root)
    check(checks, "memory_probe", probe_ok, probe_info)

    proc_ok, proc_busy = process_check()
    check(checks, "no_active_train_or_pipeline", proc_ok and len(proc_busy) == 0, {
        "query_ok": proc_ok,
        "busy_processes": proc_busy,
    })

    gpu_ok, gpu_detail, gpu_busy = gpu_check()
    check(checks, "gpu_idle", gpu_ok and len(gpu_busy) == 0, {"query_ok": gpu_ok, "detail": gpu_detail, "busy": gpu_busy})

    mem_ok, mem_info = memory_check()
    estimated_peak_gb = round(
        EXPECTED["train_total"]["points"] * ESTIMATE_BYTES_PER_POINT / 1e9 + ESTIMATE_FIXED_OVERHEAD_GB, 3
    )
    measured_peak_gb = float(probe_info.get("measured_peak_gb") or 0.0) if probe_ok else 0.0
    required_free_ram_gb = (
        round(max(float(args.min_free_ram_gb), measured_peak_gb * MEMORY_PROBE_MARGIN), 3)
        if probe_ok
        else None
    )
    available_physical_gb = float(mem_info.get("available_physical_gb", -1.0))
    free_virtual_gb = float(mem_info.get("free_virtual_gb", -1.0))
    mem_pass = (
        mem_ok
        and probe_ok
        and required_free_ram_gb is not None
        and available_physical_gb >= required_free_ram_gb
        and free_virtual_gb >= required_free_ram_gb
    )
    check(checks, "free_ram", mem_pass, {
        "minimum_gb_floor": args.min_free_ram_gb,
        "memory_probe_ok": probe_ok,
        "memory_probe_margin": MEMORY_PROBE_MARGIN,
        "measured_peak_gb": measured_peak_gb if probe_ok else None,
        "estimated_peak_ram_gb_heuristic": estimated_peak_gb,
        "required_free_ram_gb": required_free_ram_gb,
        "available_physical_gb": available_physical_gb,
        "free_virtual_gb": free_virtual_gb,
        **mem_info,
    })

    disk_target = root
    while not disk_target.exists() and disk_target != disk_target.parent:
        disk_target = disk_target.parent
    try:
        usage = shutil.disk_usage(disk_target)
        disk_info = {"target": str(disk_target), "free_gb": round(usage.free / 1e9, 3), "total_gb": round(usage.total / 1e9, 3)}
        disk_ok = usage.free / 1e9 >= float(args.min_free_disk_gb)
    except Exception as exc:  # noqa: BLE001
        disk_info = {"error": repr(exc)}
        disk_ok = False
    check(checks, "free_disk", disk_ok, {"minimum_gb": args.min_free_disk_gb, **disk_info})

    required = [
        "train_r4_3d.py",
        "r4_eval.py",
        "split_guard.py",
        "aggregate_r4_1_results.py",
        "run_r4_1_pipeline.sh",
        "r4_1_memory_probe.py",
        "r4_1_probe_contract.py",
        "make_pherc1667_labels.py",
        "vendor/vesuvius/ink_detection/stos/data.py",
    ]
    missing = [name for name in required if not (EXP_DIR / name).is_file()]
    contract_ok = not missing
    contract_detail: dict[str, Any] = {"missing": missing}
    if not missing:
        train_src = (EXP_DIR / "train_r4_3d.py").read_text(encoding="utf-8", errors="replace")
        guard_src = (EXP_DIR / "split_guard.py").read_text(encoding="utf-8", errors="replace")
        data_src = (EXP_DIR / "vendor/vesuvius/ink_detection/stos/data.py").read_text(encoding="utf-8", errors="replace")
        train_ok = (
            'choices=("r4.0", "r4.1")' in train_src
            and "write_training_parquet_streamed" in train_src
            and "compact_cells=(args.mode == \"r4.1\")" in train_src
        )
        guard_ok = (
            "train_grown" in guard_src
            and "def write_training_parquet_streamed" in guard_src
            and "r4.1 must use write_training_parquet_streamed" in guard_src
            and "iter_batches" in guard_src
            and "PHERC1667_LABELS_PATH" in guard_src
            and "def verify_pherc1667_labels" in guard_src
        )
        data_ok = (
            "class CompactCellIndex" in data_src
            and "def _load_labels_compact" in data_src
            and "compact_cells: bool = False" in data_src
        )
        contract_ok = train_ok and guard_ok and data_ok and str(root) != str(r4_0_root)
        contract_detail.update({
            "train_r4_3d_mode_r4_1_present": train_ok,
            "split_guard_mode_r4_1_present": guard_ok,
            "compact_data_path_present": data_ok,
            "separate_root_from_r4_0": str(root) != str(r4_0_root),
        })
    check(checks, "r4_1_script_contract", contract_ok, contract_detail)

    hard_names = {"split_contract", "frozen_counts", "labels_metadata", "pherc1667_labels_derived", "memory_probe", "r4_1_script_contract"}
    hard_failure = any((not c["ok"]) and c["name"] in hard_names for c in checks)
    ready = all(c["ok"] for c in checks)
    blockers = [c["name"] for c in checks if not c["ok"]]
    report = {
        "schema": "r4-1-preflight-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": str(root),
        "r4_0_root": str(r4_0_root),
        "ready": ready,
        "blockers": blockers,
        "hard_failure": hard_failure,
        "expected": EXPECTED,
        "thresholds": {
            "min_free_ram_gb_floor": args.min_free_ram_gb,
            "memory_probe_margin": MEMORY_PROBE_MARGIN,
            "measured_peak_gb": measured_peak_gb if probe_ok else None,
            "estimated_peak_ram_gb_heuristic": estimated_peak_gb,
            "required_free_ram_gb": required_free_ram_gb,
            "required_available_physical_gb": required_free_ram_gb,
            "required_free_commit_gb": required_free_ram_gb,
            "min_free_disk_gb": args.min_free_disk_gb,
        },
        "planned_config": {
            "mode": "r4.1",
            "seeds": EXPECTED["seeds"],
            "updates": EXPECTED["updates"],
            "validation_partition": "validation",
            "validation_scroll": "PHerc1667",
            "validation_patch_side": EXPECTED["validation_patch_side"],
            "validation_tiles": EXPECTED["validation_tiles"],
            "validation_bootstrap_draws": EXPECTED["validation_bootstrap_draws"],
            "pherc0139_evaluated": False,
            "holdout_opened": False,
            "gpu_training_launched_by_preflight": False,
        },
        "checks": checks,
    }
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "status": "R4_1_PREFLIGHT_READY" if ready else "R4_1_PREFLIGHT_BLOCKED",
        "ready": ready,
        "blockers": blockers,
        "hard_failure": hard_failure,
        "out": str(out_path),
    }, indent=2))
    if hard_failure:
        return 1
    if args.require_ready and not ready:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
