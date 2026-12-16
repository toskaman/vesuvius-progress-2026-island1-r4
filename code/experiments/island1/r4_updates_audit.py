#!/usr/bin/env python3
"""CPU-only audit of per-seed updates.jsonl (no torch, no volume, no holdout).

Supports legal --resume boundaries (update 1 or k*250+1) by keeping the last
occurrence of each update number, while rejecting corruption, gaps, out-of-range
updates and illegal duplicates/rewinds. Reconstructs effective training time
from total_seconds instead of trusting the session-only training_seconds field.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

EXPECTED_CHECKPOINT_INTERVAL = 250


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_int(value: Any, default: int = -1) -> int:
    """Convert JSON integer-like values without raising on null/bool/non-finite."""
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return default
    return default


def finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name}: non-finite value {value!r}")
    return out


def audit_updates_jsonl(
    path: str | Path,
    expected_updates: int,
    *,
    checkpoint_interval: int = EXPECTED_CHECKPOINT_INTERVAL,
) -> tuple[dict[str, Any], list[str]]:
    path = Path(path)
    rec: dict[str, Any] = {
        "updates_jsonl": str(path),
        "updates_jsonl_sha256": None,
        "updates_jsonl_rows": 0,
        "raw_jsonl_rows": 0,
        "unique_updates_count": 0,
        "updates_contiguous_1_to_N": False,
        "retried_updates_count": 0,
        "detected_resumes": [],
        "wall_training_seconds_including_retries": None,
        "effective_training_seconds": None,
        "missing_chunks_sum": None,
        "loss_first50_mean": None,
        "loss_last50_mean": None,
        "loss_all_mean": None,
        "grad_norm_mean": None,
        "weight_delta_l2_mean": None,
        "queries_mean": None,
        "queries_min": None,
        "queries_max": None,
        "data_seconds_sum": None,
        "data_seconds_mean": None,
        "total_seconds_mean": None,
        "remote_delta_sums": {},
    }
    if not path.is_file():
        return rec, [f"missing {path}"]
    errors: list[str] = []
    try:
        raw_rows: list[dict[str, Any]] = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"invalid updates.jsonl line {line_no}: {exc}")
                continue
            if not isinstance(item, dict):
                errors.append(f"updates.jsonl line {line_no}: not an object")
                continue
            raw_rows.append(item)
    except Exception as exc:  # noqa: BLE001
        return rec, [f"cannot read updates.jsonl: {exc}"]
    rec["raw_jsonl_rows"] = len(raw_rows)
    rec["updates_jsonl_rows"] = len(raw_rows)
    rec["updates_jsonl_sha256"] = _sha256_file(path)
    if not raw_rows:
        return rec, errors + ["updates.jsonl is empty"]
    raw_updates: list[int] = []
    valid_rows: list[tuple[int, dict[str, Any]]] = []
    for idx, row in enumerate(raw_rows):
        u = safe_int(row.get("update"), -1)
        if u < 1 or u > int(expected_updates):
            errors.append(f"update {row.get('update')!r} out of range 1..{expected_updates} (row {idx})")
            continue
        raw_updates.append(u)
        valid_rows.append((u, row))
    # Validate rewind boundaries and reject immediate duplicates / illegal rewinds.
    resumes: list[dict[str, int]] = []
    prev_u: int | None = None
    for idx, u in enumerate(raw_updates):
        if prev_u is not None:
            if u > prev_u + 1:
                errors.append(f"gap in updates.jsonl {prev_u}->{u} at raw index {idx} (missing update(s))")
            elif u <= prev_u:
                legal_boundary = u < prev_u and (u == 1 or (u - 1) % int(checkpoint_interval) == 0)
                if legal_boundary:
                    resumes.append({"raw_index": idx, "resume_update": u, "previous_update": prev_u})
                elif u == prev_u:
                    errors.append(f"duplicate immediate update {u} at raw index {idx} (illegal resume boundary)")
                else:
                    errors.append(
                        f"illegal rewind {prev_u}->{u} at raw index {idx} "
                        f"(legal resume boundaries: 1 or k*{checkpoint_interval}+1)"
                    )
        prev_u = u
    rec["detected_resumes"] = resumes
    if len(raw_rows) != len(valid_rows):
        errors.append(f"updates.jsonl has {len(raw_rows) - len(valid_rows)} row(s) with invalid update number")
    unique_updates = sorted({u for u, _ in valid_rows})
    rec["unique_updates_count"] = len(unique_updates)
    contiguous = unique_updates == list(range(1, int(expected_updates) + 1))
    rec["updates_contiguous_1_to_N"] = contiguous
    if not contiguous:
        missing = sorted(set(range(1, int(expected_updates) + 1)) - set(unique_updates))
        errors.append(
            f"updates.jsonl does not cover exactly 1..{expected_updates} "
            f"(unique={len(unique_updates)}, missing={len(missing)})"
        )
    # Last occurrence wins per update number (the run that produced checkpoint-2000.pt).
    winning: dict[int, dict[str, Any]] = {}
    for u, row in valid_rows:
        winning[u] = row
    rec["retried_updates_count"] = max(0, len(valid_rows) - len(winning))
    ordered = [winning[u] for u in sorted(winning)]
    try:
        wall_seconds = 0.0
        for idx, (_, row) in enumerate(valid_rows):
            wall_seconds += finite_number(row.get("total_seconds"), f"row {idx}.total_seconds")
        total_seconds = [finite_number(r.get("total_seconds"), "total_seconds") for r in ordered]
        data_seconds = [finite_number(r.get("data_seconds"), "data_seconds") for r in ordered]
        losses = [finite_number(r.get("loss"), "loss") for r in ordered]
        queries = [safe_int(r.get("queries"), 0) for r in ordered]
        audited = [r for r in ordered if r.get("audited") is True]
        grad_norms = [
            finite_number(r.get("grad_norm"), "grad_norm")
            for r in audited if r.get("grad_norm") is not None
        ]
        weight_deltas = [
            finite_number(r.get("weight_delta_l2"), "weight_delta_l2")
            for r in audited if r.get("weight_delta_l2") is not None
        ]
        remote_sums: dict[str, float] = {}
        for r in ordered:
            rd = r.get("remote_delta") or {}
            if not isinstance(rd, dict):
                continue
            for key, value in rd.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
                    remote_sums[key] = remote_sums.get(key, 0.0) + float(value)
        rec.update({
            "wall_training_seconds_including_retries": round(wall_seconds, 3),
            "effective_training_seconds": round(sum(total_seconds), 3),
            "missing_chunks_sum": round(remote_sums.get("missing_chunks", 0.0), 6),
            "remote_delta_sums": {k: round(v, 6) for k, v in remote_sums.items()},
            "loss_first50_mean": round(sum(losses[:50]) / len(losses[:50]), 6) if losses else None,
            "loss_last50_mean": round(sum(losses[-50:]) / len(losses[-50:]), 6) if losses else None,
            "loss_all_mean": round(sum(losses) / len(losses), 6) if losses else None,
            "grad_norm_mean": round(sum(grad_norms) / len(grad_norms), 6) if grad_norms else None,
            "weight_delta_l2_mean": round(sum(weight_deltas) / len(weight_deltas), 6) if weight_deltas else None,
            "queries_mean": round(sum(queries) / len(queries), 2) if queries else None,
            "queries_min": min(queries) if queries else None,
            "queries_max": max(queries) if queries else None,
            "data_seconds_sum": round(sum(data_seconds), 3),
            "data_seconds_mean": round(sum(data_seconds) / len(data_seconds), 4) if data_seconds else None,
            "total_seconds_mean": round(sum(total_seconds) / len(total_seconds), 4) if total_seconds else None,
        })
    except Exception as exc:  # noqa: BLE001
        errors.append(f"invalid updates.jsonl values: {exc}")
    return rec, errors
