#!/usr/bin/env python3
"""Shared contract hash for the R4.1 memory probe and preflight gate."""
from __future__ import annotations

import hashlib
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
CONTRACT_FILES = (
    "train_r4_3d.py",
    "split_guard.py",
    "make_pherc1667_labels.py",
    "r4_1_memory_probe.py",
    "vendor/vesuvius/ink_detection/stos/data.py",
)


def contract_file_digests() -> dict[str, str]:
    digests: dict[str, str] = {}
    for rel in CONTRACT_FILES:
        path = EXP_DIR / rel
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        digests[rel] = digest
    return digests


def probe_contract_sha256() -> str:
    combined = hashlib.sha256()
    for rel, digest in contract_file_digests().items():
        combined.update(rel.encode("utf-8"))
        combined.update(b":")
        combined.update(digest.encode("utf-8"))
        combined.update(b"\n")
    return combined.hexdigest()
