#!/usr/bin/env python3
"""Build MANIFEST.json and CHECKSUMS.sha256 for this release package (stdlib only).

Run after any intentional file change, then run ``repro/verify_release.py``.
Excludes .git, __pycache__, *.pyc and *.partial.
Fail-closed: refuses to rewrite MANIFEST.json once publication_status starts
with PUBLISHED (use --force-restage only for an explicit re-staging).
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_NAMES = {"CHECKSUMS.sha256", "MANIFEST.json"}
EXCLUDE_DIRS = {".git", "__pycache__", ".pytest_cache"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(ROOT).parts
        if any(part in EXCLUDE_DIRS for part in rel_parts):
            continue
        if path.name in EXCLUDE_NAMES or path.suffix == ".pyc" or path.name.endswith(".partial"):
            continue
        files.append(path)
    return sorted(files, key=lambda p: p.relative_to(ROOT).as_posix())


def read_json(rel: str) -> dict[str, Any]:
    path = ROOT / rel
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def main() -> int:
    existing = read_json("MANIFEST.json")
    if str(existing.get("publication_status", "")).startswith("PUBLISHED") and "--force-restage" not in sys.argv:
        print("REFUS: MANIFEST.json est publié; ne pas le réécrire en staging (--force-restage pour forcer)", file=sys.stderr)
        return 2
    files = package_files()
    entries: list[dict[str, Any]] = []
    for path in files:
        entries.append({
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        })
    summary = read_json("results/r4_0_3seed_summary.json")
    r42 = read_json("results/r4_2_3seed_summary.json")
    verification = read_json("results/weights_verification.json")
    external = read_json("results/external_eval_pherc0841.json")
    r41_status = read_json("results/r4_1_status.json")
    manifest: dict[str, Any] = {
        "schema": "vesuvius-progress-island1-r4-release-v1",
        "status": "PROGRESS_PRIZE_V1_1_0_STAGING_READY",
        "package": "vesuvius-progress-2026-island1-r4",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "publication_status": "STAGING_VERIFIED_NOT_PUSHED_NOT_PUBLISHED",
        "public_release_commit": None,
        "public_release_tag": "v1.1.0",
        "weights_release_tag": "v1.1.0",
        "previous_public_release_tag": "v1.0.1",
        "previous_weights_release_tag": "v1.0.0",
        "local_working_tree_status": (
            "private staging for v1.1.0: R4.0 weights unchanged; R4.2 3-seed success and "
            "weights added; R4.1 partial 2/3 reported as exploratory only; pre-registered "
            "PHerc0841 zero-shot decision recorded; not pushed and not published"
        ),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "builder": "stdlib-only seal script",
            "sys_version": sys.version.split()[0],
        },
        "audience": "Vesuvius Challenge December 2026 Progress Prizes",
        "license": {
            "original_code_documentation_aggregate_results_weights": "MIT",
            "underlying_vesuvius_data_not_redistributed": "CC BY-NC 4.0",
        },
        "headline": {
            "model": "R4.2 pre-registered fine-tune, 3 seeds (13, 27, 42) on PHerc1667 seed-only internal validation; R4.0 baseline unchanged and still included",
            "validation": "internal PHerc1667 validation only; not a holdout, not cross-scroll",
            "tiles": 1891,
            "points": 158385,
            "r4_0_average_precision_mean": summary.get("aggregate", {}).get("average_precision", {}).get("mean"),
            "r4_0_average_precision_std_sample": summary.get("aggregate", {}).get("average_precision", {}).get("std_sample"),
            "r4_2_average_precision_mean": r42.get("aggregate", {}).get("average_precision", {}).get("mean"),
            "r4_2_average_precision_std_sample": r42.get("aggregate", {}).get("average_precision", {}).get("std_sample"),
            "r4_2_best_f0_5_mean": r42.get("aggregate", {}).get("best_f0_5", {}).get("mean"),
            "r4_2_f0_5_at_0_5_mean": r42.get("aggregate", {}).get("f0_5_at_0_5", {}).get("mean"),
            "r4_2_delta_ap_vs_r4_0_mean": r42.get("aggregate", {}).get("delta_ap_vs_r4_0_same_seed", {}).get("mean"),
            "r4_2_pre_registered_verdict": r42.get("pre_registered_success", {}).get("verdict"),
            "external_eval_pherc0841_decision": external.get("decision", {}).get("status"),
        },
        "r4_1_reported": True,
        "r4_1_status": r41_status.get("status"),
        "r4_1_promotion_claimed": False,
        "r4_2_released": True,
        "weights_released": ["r4_0_seed13_teacher.pt", "r4_0_seed27_teacher.pt", "r4_0_seed42_teacher.pt", "r4_2_seed13_teacher.pt", "r4_2_seed27_teacher.pt", "r4_2_seed42_teacher.pt"],
        "governance": {
            "pherc0139_evaluated": False,
            "holdout_evaluated": False,
            "paris4_accessed": False,
            "raw_scans_redistributed": False,
            "labels_redistributed": False,
            "coordinates_redistributed": False,
            "per_point_scores_redistributed": False,
            "readable_text_claimed": False,
            "prize_outcome_claimed": False,
        },
        "weights_verified": verification.get("status") == "WEIGHTS_VERIFICATION_PASS",
        "files": entries,
    }
    manifest_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    (ROOT / "MANIFEST.json").write_text(manifest_text, encoding="utf-8", newline="\n")

    all_files = package_files() + [ROOT / "MANIFEST.json"]
    lines = []
    for path in sorted(all_files, key=lambda p: p.relative_to(ROOT).as_posix()):
        rel = path.relative_to(ROOT).as_posix()
        lines.append(f"{sha256_file(path)}  {rel}")
    (ROOT / "CHECKSUMS.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({
        "status": "MANIFEST_SEALED",
        "manifest_files": len(entries),
        "checksums_files": len(lines),
        "total_bytes": sum(e["bytes"] for e in entries),
        "manifest": "MANIFEST.json",
        "checksums": "CHECKSUMS.sha256",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
