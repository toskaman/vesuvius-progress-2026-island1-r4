#!/usr/bin/env python3
"""Build MANIFEST.json and CHECKSUMS.sha256 for this release package (stdlib only).

Run after any intentional file change, then run ``repro/verify_release.py``.
Excludes .git, __pycache__, *.pyc and *.partial.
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
    with path.open("rb") as handle:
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


def main() -> int:
    files = package_files()
    entries: list[dict[str, Any]] = []
    for path in files:
        entries.append({
            "path": path.relative_to(ROOT).as_posix(),
            "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
        })
    summary_path = ROOT / "results" / "r4_0_3seed_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    verification_path = ROOT / "results" / "weights_verification.json"
    verification = json.loads(verification_path.read_text(encoding="utf-8")) if verification_path.is_file() else {}
    manifest: dict[str, Any] = {
        "schema": "vesuvius-progress-island1-r4-release-v1",
        "status": "R4_0_PUBLIC_RELEASE_READY",
        "package": "vesuvius-progress-2026-island1-r4",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "publication_status": "published on GitHub (toskaman/vesuvius-progress-2026-island1-r4, release v1.0.1 with post-v1.0.0 additions; R4.0 weights unchanged from v1.0.0); prize form not submitted",
        "public_release_commit": "b86fd26e03bcc9cf22ac8c5e275d7d0a0485e10c",
        "public_release_tag": "v1.0.1",
        "weights_release_tag": "v1.0.0",
        "local_working_tree_status": "post-v1.0.0 additions published in release v1.0.1 (qualitative example, 3-seed ensemble evaluation, negative cheap-improvement tests and a negative surface 3D->2D variant test; nothing adopted); R4.0 weights unchanged from v1.0.0 (b86fd26)",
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
            "model": "R4.0 seed-only 3D ink detector, 3 seeds (13, 27, 42)",
            "validation": "internal PHerc1667 validation only; not a holdout",
            "tiles": 1891,
            "points": 158385,
            "average_precision_mean": 0.4727650209719041,
            "average_precision_std_sample": 0.014580769530630788,
            "best_f0_5_mean": 0.4980721825860885,
            "best_f0_5_std_sample": 0.014421580340655833,
            "f0_5_at_0_5_mean": 0.4930155819181395,
            "f0_5_at_0_5_std_sample": 0.009724467420119112,
        },
        "r4_1_reported": False,
        "governance": {
            "pherc0139_evaluated": False,
            "holdout_evaluated": False,
            "paris4_accessed": False,
            "raw_scans_redistributed": False,
            "labels_redistributed": False,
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
