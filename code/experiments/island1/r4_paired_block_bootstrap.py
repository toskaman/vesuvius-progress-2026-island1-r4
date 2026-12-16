#!/usr/bin/env python3
"""Paired spatial block bootstrap for R4.1 vs R4.0 on PHerc1667 internal validation.

Two explicit steps:
  1. --score (GPU, ONLY after R4.1 PIPELINE_DONE and no active training): score the
     six checkpoints (3 R4.0 + 3 R4.1) on the exact 1 891-tile / 158 385-point
     PHerc1667 validation partition and save aligned per-point score caches under
     <root>/val_scores/seed_<S>.npz.
  2. default analyze (CPU-only, no torch, no volume; run in a FRESH process
     after --score exited 0): verify bit-identical (point_indices, y_true,
     voxel_zyx) alignment across all six caches, then run the SAME block
     resamples (block_side_vox=1043, draws=1000, seed=13) on R4.0 and R4.1 for
     each seed and for the 3-seed probability ensemble.

Never opens PHerc0139, never evaluates the holdout, never opens PHercParis4.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from r4_updates_audit import safe_int

EXPECTED_POINTS = 158385
EXPECTED_POSITIVE = 63249
EXPECTED_NEGATIVE = 95136
EXPECTED_TILES = 1891
EXPECTED_PATCH_SIDE = 128
EXPECTED_BLOCK_SIDE_VOX = 1043
EXPECTED_N_BLOCKS = 229
EXPECTED_DRAWS = 1000
EXPECTED_BOOTSTRAP_SEED = 13
EXPECTED_SPACING_UM = 2.399
EXPECTED_VIEW_SIDE = 96
EXPECTED_SCROLL = "PHerc1667"
EXPECTED_SPLIT_SHA256 = "5cc98c0de7af76fcb113c55344efd0d8273d3af345ecf56e1a9bb782e866ca3f"
EXPECTED_LABELS_SHA256 = "098b0d98e6b652981e8cdae2795c5b75bc110f7a241aed88d0797204790b4a35"
URL = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr"
)
DEFAULT_SEEDS = (13, 27, 42)
DEFAULT_R4_0_ROOT = Path("G:/Papyrus/data/cycle4/r4_0")
DEFAULT_R4_1_ROOT = Path("G:/Papyrus/data/cycle4/r4_1")
DEFAULT_OUT_JSON = Path("G:/Papyrus/data/cycle4/comparisons/paired_bootstrap_r4_1_vs_r4_0.json")
DEFAULT_OUT_MD = Path("G:/Papyrus/wt-island1/experiments/island1/R4_1_VS_R4_0_PAIRED_BOOTSTRAP.md")
METRICS = ("average_precision", "best_f0_5", "f0_5_at_0_5")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_number(value: Any) -> float | None:
    if value is None:
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.uint8)
    s = np.asarray(scores, dtype=np.float64)
    if len(y) == 0:
        return float("nan")
    positives = int(y.sum())
    if positives == 0 or positives == len(y):
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    tp = np.cumsum(ys, dtype=np.float64)
    fp = np.cumsum(1 - ys, dtype=np.float64)
    precision = tp / (tp + fp)
    recall = tp / positives
    keep = np.r_[ss[:-1] != ss[1:], True]
    precision = precision[keep]
    recall = recall[keep]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def best_f_beta(y_true: np.ndarray, scores: np.ndarray, beta: float = 0.5) -> tuple[float, float]:
    y = np.asarray(y_true, dtype=np.uint8)
    s = np.asarray(scores, dtype=np.float64)
    positives = int(y.sum()) if len(y) else 0
    if len(y) == 0 or positives == 0:
        return float("nan"), float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    tp = np.cumsum(ys, dtype=np.float64)
    fp = np.cumsum(1 - ys, dtype=np.float64)
    keep = np.r_[ss[:-1] != ss[1:], True]
    tp = tp[keep]
    fp = fp[keep]
    thresholds = ss[keep]
    fn = float(positives) - tp
    beta2 = beta * beta
    denom = (1.0 + beta2) * tp + beta2 * fn + fp
    f = np.divide((1.0 + beta2) * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    idx = int(np.argmax(f))
    return float(f[idx]), float(thresholds[idx])


def f_beta_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float, beta: float = 0.5) -> float:
    y = np.asarray(y_true, dtype=np.uint8)
    pred = np.asarray(scores, dtype=np.float64) >= float(threshold)
    tp = float(np.sum((pred == 1) & (y == 1)))
    fp = float(np.sum((pred == 1) & (y == 0)))
    fn = float(np.sum((pred == 0) & (y == 1)))
    beta2 = beta * beta
    denom = (1.0 + beta2) * tp + beta2 * fn + fp
    return float((1.0 + beta2) * tp / denom) if denom > 0 else 0.0


def _ap_and_best_f(y_true: np.ndarray, scores: np.ndarray, beta: float = 0.5) -> tuple[float, float, float]:
    """One sort computes AP and best F_beta together (same tie handling as r4_eval)."""
    y = np.asarray(y_true, dtype=np.uint8)
    s = np.asarray(scores, dtype=np.float64)
    positives = int(y.sum()) if len(y) else 0
    if len(y) == 0 or positives == 0 or positives == len(y):
        return float("nan"), float("nan"), float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    tp = np.cumsum(ys, dtype=np.float64)
    fp = np.cumsum(1 - ys, dtype=np.float64)
    keep = np.r_[ss[:-1] != ss[1:], True]
    tp_k = tp[keep]
    fp_k = fp[keep]
    thresholds = ss[keep]
    precision = tp_k / (tp_k + fp_k)
    recall = tp_k / float(positives)
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    fn = float(positives) - tp_k
    beta2 = beta * beta
    denom = (1.0 + beta2) * tp_k + beta2 * fn + fp_k
    f = np.divide((1.0 + beta2) * tp_k, denom, out=np.zeros_like(tp_k), where=denom > 0)
    idx = int(np.argmax(f))
    return ap, float(f[idx]), float(thresholds[idx])


def summarize_draws(draws: list[float], n_draws: int) -> dict[str, Any]:
    arr = np.asarray(draws, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "finite_draws": 0,
                "n_draws": int(n_draws), "prob_delta_le_zero": None, "prob_delta_gt_zero": None}
    return {
        "mean": json_number(float(finite.mean())),
        "ci95_low": json_number(float(np.percentile(finite, 2.5))),
        "ci95_high": json_number(float(np.percentile(finite, 97.5))),
        "finite_draws": int(len(finite)),
        "n_draws": int(n_draws),
        "prob_delta_le_zero": float(np.mean(finite <= 0.0)),
        "prob_delta_gt_zero": float(np.mean(finite > 0.0)),
    }


def _validate_arrays(cache: dict[str, np.ndarray], *, expected_points: int) -> list[str]:
    errors: list[str] = []
    for key in ("point_indices", "y_true", "scores", "voxel_zyx"):
        if key not in cache:
            errors.append(f"missing array {key}")
    if errors:
        return errors
    idx = np.asarray(cache["point_indices"], dtype=np.int64)
    y = np.asarray(cache["y_true"], dtype=np.uint8)
    scores = np.asarray(cache["scores"], dtype=np.float32)
    voxel = np.asarray(cache["voxel_zyx"], dtype=np.int64)
    if idx.ndim != 1 or y.ndim != 1 or scores.ndim != 1 or voxel.ndim != 2 or voxel.shape[1] != 3:
        errors.append("bad array shapes")
        return errors
    if not (len(idx) == len(y) == len(scores) == len(voxel)):
        errors.append("array lengths differ")
        return errors
    if len(idx) != int(expected_points):
        errors.append(f"points {len(idx)} != {expected_points}")
    if not np.array_equal(idx, np.arange(len(idx), dtype=np.int64)):
        errors.append("point_indices must be exactly 0..N-1")
    if not np.isfinite(scores).all():
        errors.append("non-finite cached scores")
    if expected_points == EXPECTED_POINTS:
        pos = int(y.sum())
        if pos != EXPECTED_POSITIVE or int(len(y) - pos) != EXPECTED_NEGATIVE:
            errors.append(f"positive/negative counts {pos}/{len(y) - pos} != {EXPECTED_POSITIVE}/{EXPECTED_NEGATIVE}")
    elif int(y.sum()) == 0 or int(y.sum()) == len(y):
        errors.append("cache needs both classes")
    return errors


def load_cache(path: Path, *, arm: str, seed: int, expected_points: int = EXPECTED_POINTS,
               require_meta: bool = True) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    if not path.is_file():
        return None, [f"{arm} seed {seed}: missing cache {path}"]
    try:
        with np.load(path, allow_pickle=False) as data:
            arrays = {key: np.asarray(data[key]) for key in data.files if key != "meta_json"}
            meta_raw = data["meta_json"].item() if "meta_json" in data.files else None
    except Exception as exc:  # noqa: BLE001
        return None, [f"{arm} seed {seed}: cannot load {path} ({exc})"]
    errors.extend(f"{arm} seed {seed}: {e}" for e in _validate_arrays(arrays, expected_points=expected_points))
    meta: dict[str, Any] = {}
    if meta_raw is not None:
        try:
            meta = json.loads(str(meta_raw))
            if not isinstance(meta, dict):
                raise ValueError("meta_json is not an object")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{arm} seed {seed}: invalid meta_json ({exc})")
            meta = {}
    elif require_meta:
        errors.append(f"{arm} seed {seed}: missing meta_json")
    if require_meta and meta:
        if meta.get("schema") != "r4-val-score-cache-v1":
            errors.append(f"{arm} seed {seed}: meta schema invalid")
        if meta.get("arm") != arm or safe_int(meta.get("seed"), -1) != int(seed):
            errors.append(f"{arm} seed {seed}: meta arm/seed mismatch")
        if meta.get("partition") != "validation" or meta.get("scroll") != EXPECTED_SCROLL:
            errors.append(f"{arm} seed {seed}: meta partition/scroll invalid")
        if meta.get("pherc0139_evaluated") is not False:
            errors.append(f"{arm} seed {seed}: meta does not assert zero PHerc0139")
        if meta.get("holdout_evaluated") is not False:
            errors.append(f"{arm} seed {seed}: meta does not assert zero holdout")
    if errors:
        return None, errors
    return {"arrays": arrays, "meta": meta, "path": str(path), "sha256": sha256_file(path)}, []


def verify_alignment(caches: dict[str, dict[int, dict[str, Any]]], seeds: tuple[int, ...]) -> list[str]:
    errors: list[str] = []
    reference: dict[str, np.ndarray] | None = None
    ref_label = ""
    for arm in ("r4_0", "r4_1"):
        for seed in seeds:
            entry = (caches.get(arm) or {}).get(int(seed))
            if entry is None:
                errors.append(f"missing cache {arm} seed {seed}")
                continue
            arrays = entry["arrays"]
            if reference is None:
                reference = {key: arrays[key] for key in ("point_indices", "y_true", "voxel_zyx")}
                ref_label = f"{arm}/seed_{seed}"
                continue
            for key in ("point_indices", "y_true", "voxel_zyx"):
                if not np.array_equal(reference[key], arrays[key]):
                    errors.append(f"alignment mismatch {key}: {arm}/seed_{seed} vs {ref_label}")
    return errors


def compute_block_indices(voxel_zyx: np.ndarray, block_side_vox: int = EXPECTED_BLOCK_SIDE_VOX) -> tuple[list[np.ndarray], int]:
    blocks = np.floor(voxel_zyx.astype(np.int64) / int(block_side_vox)).astype(np.int64)
    _, inverse = np.unique(blocks, axis=0, return_inverse=True)
    n_blocks = int(inverse.max()) + 1 if len(inverse) else 0
    if n_blocks == 0:
        raise ValueError("empty bootstrap input")
    block_indices = [np.flatnonzero(inverse == i) for i in range(n_blocks)]
    return block_indices, n_blocks


def paired_block_bootstrap(
    caches: dict[str, dict[int, dict[str, Any]]],
    *,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    draws: int = EXPECTED_DRAWS,
    bootstrap_seed: int = EXPECTED_BOOTSTRAP_SEED,
    block_side_vox: int = EXPECTED_BLOCK_SIDE_VOX,
    expected_points: int = EXPECTED_POINTS,
    expected_blocks: int | None = EXPECTED_N_BLOCKS,
    require_meta: bool = False,
) -> dict[str, Any]:
    """Run paired spatial block bootstrap; CPU only, aligned arrays required."""
    errors: list[str] = []
    normalized: dict[str, dict[int, dict[str, Any]]] = {"r4_0": {}, "r4_1": {}}
    for arm in ("r4_0", "r4_1"):
        for seed in seeds:
            entry = (caches.get(arm) or {}).get(int(seed))
            if entry is None:
                errors.append(f"missing cache {arm} seed {seed}")
                continue
            arrays = entry.get("arrays", entry)
            arr_errors = _validate_arrays(arrays, expected_points=expected_points)
            errors.extend(f"{arm} seed {seed}: {e}" for e in arr_errors)
            if require_meta:
                meta = entry.get("meta") if isinstance(entry, dict) else None
                if not isinstance(meta, dict) or not meta:
                    errors.append(f"{arm} seed {seed}: missing meta with require_meta=True")
                else:
                    if meta.get("schema") != "r4-val-score-cache-v1":
                        errors.append(f"{arm} seed {seed}: meta schema invalid")
                    if meta.get("partition") != "validation" or meta.get("scroll") != EXPECTED_SCROLL:
                        errors.append(f"{arm} seed {seed}: meta partition/scroll invalid")
                    if meta.get("pherc0139_evaluated") is not False:
                        errors.append(f"{arm} seed {seed}: meta does not assert zero PHerc0139")
                    if meta.get("holdout_evaluated") is not False:
                        errors.append(f"{arm} seed {seed}: meta does not assert zero holdout")
            normalized[arm][int(seed)] = entry
    if errors:
        raise ValueError("invalid caches: " + "; ".join(errors))
    align_errors = verify_alignment(normalized, seeds)
    if align_errors:
        raise ValueError("alignment failure: " + "; ".join(align_errors))
    first = normalized["r4_0"][int(seeds[0])]
    first_arrays = first.get("arrays", first)
    y_true = np.asarray(first_arrays["y_true"], dtype=np.uint8)
    voxel = np.asarray(first_arrays["voxel_zyx"], dtype=np.int64)
    block_indices, n_blocks = compute_block_indices(voxel, block_side_vox)
    if expected_blocks is not None and n_blocks != int(expected_blocks):
        raise ValueError(f"n_blocks {n_blocks} != expected {expected_blocks}")
    ens_scores = {
        arm: np.mean([np.asarray(normalized[arm][int(s)].get("arrays", normalized[arm][int(s)])["scores"], dtype=np.float64)
                      for s in seeds], axis=0)
        for arm in ("r4_0", "r4_1")
    }
    # Full-sample observed metrics (same point order for every arm/seed).
    observed: dict[str, Any] = {"per_seed": {}, "ensemble": {}}
    for arm in ("r4_0", "r4_1"):
        observed["per_seed"][arm] = {}
        for seed in seeds:
            arrays = normalized[arm][int(seed)].get("arrays", normalized[arm][int(seed)])
            s = np.asarray(arrays["scores"], dtype=np.float64)
            ap, best, thr = _ap_and_best_f(y_true, s)
            observed["per_seed"][arm][str(seed)] = {
                "average_precision": json_number(ap),
                "best_f0_5": json_number(best),
                "best_f0_5_threshold": json_number(thr),
                "f0_5_at_0_5": json_number(f_beta_at_threshold(y_true, s, 0.5)),
            }
        s_ens = ens_scores[arm]
        ap_e, best_e, thr_e = _ap_and_best_f(y_true, s_ens)
        observed["ensemble"][arm] = {
            "average_precision": json_number(ap_e),
            "best_f0_5": json_number(best_e),
            "best_f0_5_threshold": json_number(thr_e),
            "f0_5_at_0_5": json_number(f_beta_at_threshold(y_true, s_ens, 0.5)),
        }
    # Bootstrap draws: same block indices for all models in each draw.
    draw_values: dict[str, dict[str, list[float]]] = {
        "r4_0": {str(s): {m: [] for m in METRICS} for s in seeds},
        "r4_1": {str(s): {m: [] for m in METRICS} for s in seeds},
        "ensemble": {arm: {m: [] for m in METRICS} for arm in ("r4_0", "r4_1")},
    }
    rng = np.random.default_rng(int(bootstrap_seed))
    seed_arrays = {
        arm: {str(s): np.asarray(normalized[arm][int(s)].get("arrays", normalized[arm][int(s)])["scores"], dtype=np.float64)
              for s in seeds}
        for arm in ("r4_0", "r4_1")
    }
    for _ in range(int(draws)):
        chosen = rng.integers(0, n_blocks, size=n_blocks)
        idx = np.concatenate([block_indices[int(b)] for b in chosen])
        y_b = y_true[idx]
        for arm in ("r4_0", "r4_1"):
            for seed in seeds:
                s_b = seed_arrays[arm][str(seed)][idx]
                ap, best, _ = _ap_and_best_f(y_b, s_b)
                draw_values[arm][str(seed)]["average_precision"].append(ap)
                draw_values[arm][str(seed)]["best_f0_5"].append(best)
                draw_values[arm][str(seed)]["f0_5_at_0_5"].append(f_beta_at_threshold(y_b, s_b, 0.5))
            s_b = ens_scores[arm][idx]
            ap, best, _ = _ap_and_best_f(y_b, s_b)
            draw_values["ensemble"][arm]["average_precision"].append(ap)
            draw_values["ensemble"][arm]["best_f0_5"].append(best)
            draw_values["ensemble"][arm]["f0_5_at_0_5"].append(f_beta_at_threshold(y_b, s_b, 0.5))
    paired: dict[str, Any] = {"per_seed": {}, "ensemble": {}}
    per_seed_ap_ci_low_positive = 0
    finite_all = True
    for arm in ("r4_0", "r4_1"):
        for seed in seeds:
            for metric in METRICS:
                if len([v for v in draw_values[arm][str(seed)][metric] if math.isfinite(v)]) != int(draws):
                    finite_all = False
    for arm in ("r4_0", "r4_1"):
        for metric in METRICS:
            if len([v for v in draw_values["ensemble"][arm][metric] if math.isfinite(v)]) != int(draws):
                finite_all = False
    for seed in seeds:
        r0 = observed["per_seed"]["r4_0"][str(seed)]
        r1 = observed["per_seed"]["r4_1"][str(seed)]
        obs_delta = {m: (float(r1[m]) - float(r0[m])) if r0[m] is not None and r1[m] is not None else None for m in METRICS}
        boot_delta: dict[str, Any] = {}
        for metric in METRICS:
            deltas = [
                float(a) - float(b)
                for a, b in zip(draw_values["r4_1"][str(seed)][metric], draw_values["r4_0"][str(seed)][metric])
                if math.isfinite(a) and math.isfinite(b)
            ]
            boot_delta[metric] = summarize_draws(deltas, int(draws))
        ci_low = boot_delta["average_precision"]["ci95_low"]
        if ci_low is not None and ci_low > 0.0:
            per_seed_ap_ci_low_positive += 1
        paired["per_seed"][str(seed)] = {
            "seed": int(seed),
            "r4_0": r0, "r4_1": r1, "observed_delta": obs_delta,
            "bootstrap_delta": boot_delta,
        }
    r0e = observed["ensemble"]["r4_0"]
    r1e = observed["ensemble"]["r4_1"]
    ens_obs_delta = {m: (float(r1e[m]) - float(r0e[m])) if r0e[m] is not None and r1e[m] is not None else None for m in METRICS}
    ens_boot_delta: dict[str, Any] = {}
    for metric in METRICS:
        deltas = [
            float(a) - float(b)
            for a, b in zip(draw_values["ensemble"]["r4_1"][metric], draw_values["ensemble"]["r4_0"][metric])
            if math.isfinite(a) and math.isfinite(b)
        ]
        ens_boot_delta[metric] = summarize_draws(deltas, int(draws))
    ap_ci_low = ens_boot_delta["average_precision"]["ci95_low"]
    confirmed = bool(
        finite_all
        and ap_ci_low is not None and ap_ci_low > 0.0
        and per_seed_ap_ci_low_positive >= 2
    )
    return {
        "schema": "r4-paired-block-bootstrap-v1",
        "status": "PAIRED_BOOTSTRAP_DONE",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "verdict": "PAIRED_BOOTSTRAP_CONFIRMED" if confirmed else "PAIRED_BOOTSTRAP_NOT_CONFIRMED",
        "paired_bootstrap_confirmed": confirmed,
        "config": {
            "seeds": [int(s) for s in seeds],
            "draws": int(draws),
            "bootstrap_seed": int(bootstrap_seed),
            "block_side_vox": int(block_side_vox),
            "block_side_mm": round(int(block_side_vox) * EXPECTED_SPACING_UM / 1000.0, 6),
            "n_blocks": int(n_blocks),
            "points": int(len(y_true)),
            "positive_points": int(y_true.sum()),
            "negative_points": int(len(y_true) - int(y_true.sum())),
            "partition": "validation",
            "scroll": EXPECTED_SCROLL,
            "all_finite_draws": bool(finite_all),
        },
        "observed": observed,
        "observed_delta": {
            "per_seed": {str(s): paired["per_seed"][str(s)]["observed_delta"] for s in seeds},
            "ensemble": ens_obs_delta,
        },
        "paired": {
            "per_seed": paired["per_seed"],
            "ensemble": {"r4_0": r0e, "r4_1": r1e, "observed_delta": ens_obs_delta, "bootstrap_delta": ens_boot_delta},
        },
        "decision_rule": {
            "requires": "ensemble paired 95% CI lower bound of delta AP > 0 AND at least 2/3 seeds paired CI lower bound > 0 AND all finite draws",
            "ensemble_ap_ci95_low": ap_ci_low,
            "per_seed_ap_ci95_low_positive_count": int(per_seed_ap_ci_low_positive),
            "all_finite_draws": bool(finite_all),
        },
        "limits": [
            "Internal PHerc1667 validation only; not holdout and not a competition score.",
            "Paired block bootstrap resamples the same spatial blocks for R4.0 and R4.1; it does not open PHerc0139.",
            "best_f0_5 re-optimises the threshold inside each bootstrap draw (optimistic); f0_5_at_0_5 uses fixed 0.5.",
            "3-seed ensemble mean probabilities are evaluated on the same points; no TTA is applied here.",
        ],
        "pherc0139_evaluated": False,
        "holdout_evaluated": False,
        "paris4_included": False,
    }


def _fmt_signed(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return "n/a"
    try:
        v = float(value)
    except Exception:  # noqa: BLE001
        return "n/a"
    return f"{v:+.6f}" if math.isfinite(v) else "n/a"


def _fmt_prob(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return "n/a"
    try:
        v = float(value)
    except Exception:  # noqa: BLE001
        return "n/a"
    return f"{v:.3f}" if math.isfinite(v) else "n/a"


def render_md(result: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# R4.1 vs R4.0 — bootstrap spatial par blocs apparié (PHerc1667 interne)")
    lines.append("")
    lines.append(f"- Statut : **{result['status']}** ; verdict : **`{result['verdict']}`**")
    lines.append(f"- Généré (UTC) : `{result['generated_at_utc']}`")
    cfg = result["config"]
    lines.append(
        f"- {cfg['draws']} tirages, blocs {cfg['block_side_vox']} vox ({cfg['block_side_mm']} mm), "
        f"{cfg['n_blocks']} blocs, seed bootstrap {cfg['bootstrap_seed']}, {cfg['points']} points "
        f"({cfg['positive_points']} positifs / {cfg['negative_points']} négatifs)."
    )
    lines.append("- **PHerc0139 : non évalué, holdout non ouvert. Aucun Paris4.**")
    lines.append("- Même tirage de blocs appliqué simultanément à R4.0 et R4.1 ; alignement voxel bit-à-bit vérifié.")
    lines.append("")
    lines.append("## Delta AP apparié (R4.1 − R4.0)")
    lines.append("")
    lines.append("| Modèle | ΔAP observé | Moyenne bootstrap | IC95 apparié | P(ΔAP≤0) | Tirages finis |")
    lines.append("|---|---:|---:|---|---:|---:|")
    ens = result["paired"]["ensemble"]
    ap = ens["bootstrap_delta"]["average_precision"]
    lines.append(
        f"| Ensemble 3 seeds | {_fmt_signed(ens['observed_delta'].get('average_precision'))} | {_fmt_signed(ap.get('mean'))} | "
        f"[{_fmt_signed(ap.get('ci95_low'))}; {_fmt_signed(ap.get('ci95_high'))}] | {_fmt_prob(ap.get('prob_delta_le_zero'))} | {ap.get('finite_draws', 'n/a')}/{ap.get('n_draws', 'n/a')} |"
    )
    for seed in cfg["seeds"]:
        row = result["paired"]["per_seed"][str(seed)]
        ap = row["bootstrap_delta"]["average_precision"]
        lines.append(
            f"| Seed {seed} | {_fmt_signed(row['observed_delta'].get('average_precision'))} | {_fmt_signed(ap.get('mean'))} | "
            f"[{_fmt_signed(ap.get('ci95_low'))}; {_fmt_signed(ap.get('ci95_high'))}] | {_fmt_prob(ap.get('prob_delta_le_zero'))} | {ap.get('finite_draws', 'n/a')}/{ap.get('n_draws', 'n/a')} |"
        )
    lines.append("")
    lines.append("## Delta F0.5 (secondaire)")
    lines.append("")
    lines.append("| Modèle | Δbest F0.5 (IC95) | ΔF0.5@0.5 (IC95) |")
    lines.append("|---|---|---|")
    for label, entry in [("Ensemble 3 seeds", ens)] + [(f"Seed {s}", result["paired"]["per_seed"][str(s)]) for s in cfg["seeds"]]:
        b = entry["bootstrap_delta"]["best_f0_5"]
        f = entry["bootstrap_delta"]["f0_5_at_0_5"]
        lines.append(
            f"| {label} | {_fmt_signed(entry['observed_delta'].get('best_f0_5'))} [{_fmt_signed(b.get('ci95_low'))}; {_fmt_signed(b.get('ci95_high'))}] | "
            f"{_fmt_signed(entry['observed_delta'].get('f0_5_at_0_5'))} [{_fmt_signed(f.get('ci95_low'))}; {_fmt_signed(f.get('ci95_high'))}] |"
        )
    lines.append("")
    lines.append("## Règle de décision")
    lines.append("")
    dec = result["decision_rule"]
    lines.append(f"- {dec['requires']}")
    lines.append(f"- Borne basse IC95 ensemble ΔAP : {_fmt_signed(dec.get('ensemble_ap_ci95_low'))}")
    lines.append(f"- Seeds avec borne basse IC95 ΔAP > 0 : {dec['per_seed_ap_ci95_low_positive_count']}/{len(cfg['seeds'])}")
    lines.append(f"- Tous les tirages finis : {dec['all_finite_draws']}")
    lines.append(f"- **Verdict : `{result['verdict']}`**")
    lines.append("")
    for lim in result["limits"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def _status_done(root: Path) -> tuple[bool, str]:
    path = root / "pipeline_status.txt"
    if not path.is_file():
        return False, f"missing {path}"
    try:
        first = (path.read_text(encoding="utf-8").splitlines() or [""])[0].strip()
    except Exception as exc:  # noqa: BLE001
        return False, f"cannot read {path} ({exc})"
    return first.startswith("PIPELINE_DONE"), first


def verify_cache_against_validation_eval(entry: dict[str, Any], arm: str, seed: int, root: Path) -> list[str]:
    errors: list[str] = []
    val_path = root / f"seed_{seed}" / "validation_eval.json"
    if not val_path.is_file():
        return [f"{arm} seed {seed}: missing {val_path}"]
    try:
        val = json.loads(val_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [f"{arm} seed {seed}: invalid validation_eval ({exc})"]
    if val.get("status") != "EVAL_PASS" or val.get("partition") != "validation" or val.get("scroll") != EXPECTED_SCROLL:
        errors.append(f"{arm} seed {seed}: validation_eval status/partition/scroll invalid")
    meta = entry.get("meta") or {}
    if meta.get("validation_sha256") != sha256_file(val_path):
        errors.append(f"{arm} seed {seed}: cache meta validation_sha256 mismatch")
    metrics = val.get("metrics") or {}
    arrays = entry["arrays"]
    y = np.asarray(arrays["y_true"], dtype=np.uint8)
    s = np.asarray(arrays["scores"], dtype=np.float64)
    ap, best, _ = _ap_and_best_f(y, s)
    fixed = f_beta_at_threshold(y, s, 0.5)
    for key, observed in (("average_precision", ap), ("best_f0_5", best), ("f0_5_at_0_5", fixed)):
        try:
            expected = float(metrics[key])
        except Exception:  # noqa: BLE001
            errors.append(f"{arm} seed {seed}: validation_eval missing {key}")
            continue
        if not math.isclose(observed, expected, abs_tol=1e-5):
            errors.append(f"{arm} seed {seed}: cached {key} {observed:.8f} != validation_eval {expected:.8f}")
    return errors


def scores_dir_for(root: Path, arm: str, scores_root: Path | None) -> Path:
    """Where aligned validation caches live: <scores-root>/<arm> or <root>/val_scores."""
    if scores_root is not None:
        return Path(scores_root) / arm
    return Path(root) / "val_scores"


def load_real_caches(r4_0_root: Path, r4_1_root: Path, seeds: tuple[int, ...],
                     *, expected_points: int = EXPECTED_POINTS,
                     scores_root: Path | None = None) -> tuple[dict[str, dict[int, dict[str, Any]]], list[str], dict[str, Any]]:
    errors: list[str] = []
    caches: dict[str, dict[int, dict[str, Any]]] = {"r4_0": {}, "r4_1": {}}
    roots = {"r4_0": r4_0_root, "r4_1": r4_1_root}
    for arm in ("r4_0", "r4_1"):
        done, status = _status_done(roots[arm])
        if not done:
            errors.append(f"{arm}: pipeline_status not PIPELINE_DONE ({status!r})")
        for seed in seeds:
            cache_path = scores_dir_for(roots[arm], arm, scores_root) / f"seed_{seed}.npz"
            entry, errs = load_cache(cache_path, arm=arm, seed=seed,
                                     expected_points=expected_points, require_meta=True)
            errors.extend(errs)
            if entry is None:
                continue
            if expected_points == EXPECTED_POINTS:
                errors.extend(verify_cache_against_validation_eval(entry, arm, seed, roots[arm]))
                ckpt_path = roots[arm] / f"seed_{seed}" / "checkpoint-2000.pt"
                if not ckpt_path.is_file():
                    errors.append(f"{arm} seed {seed}: missing checkpoint {ckpt_path}")
                elif entry["meta"].get("checkpoint_sha256") != sha256_file(ckpt_path):
                    errors.append(f"{arm} seed {seed}: cache meta checkpoint_sha256 mismatch")
            caches[arm][int(seed)] = entry
    alignment_errors = verify_alignment(caches, seeds) if not errors else []
    errors.extend(alignment_errors)
    hashes: dict[str, Any] = {}
    for arm in ("r4_0", "r4_1"):
        hashes[arm] = {}
        for s in seeds:
            if int(s) in caches[arm]:
                val_path = roots[arm] / f"seed_{s}" / "validation_eval.json"
                hashes[arm][str(s)] = {
                    "cache_sha256": caches[arm][int(s)]["sha256"],
                    "validation_sha256": sha256_file(val_path) if val_path.is_file() else None,
                }
            else:
                hashes[arm][str(s)] = None
    return caches, errors, hashes


def score_validation_cache(
    *, arm: str, seed: int, root: Path, checkpoint_update: int = 2000,
    patch_side: int = EXPECTED_PATCH_SIDE, spacing_um: float = EXPECTED_SPACING_UM,
    batch_size: int = 8, device: str = "cuda", weights: str = "teacher",
    cache_dir: Path | None = None, cache_max_gb: float = 50.0,
    scores_root: Path | None = None,
) -> dict[str, Any]:
    """GPU scoring of one checkpoint on PHerc1667 validation ONLY; saves aligned cache."""
    import torch
    from vesuvius.ink_detection.stos.infer import infer_bbox
    from vesuvius.ink_detection.stos.model import load_checkpoint
    from vesuvius.ink_detection.volume_io import CroppedVolumeView, open_volume
    import split_guard
    from r4_eval import load_partition_samples, max_crop_side_vox

    run_dir = root / f"seed_{seed}"
    checkpoint = run_dir / f"checkpoint-{checkpoint_update}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing checkpoint {checkpoint}")
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    model, _ = load_checkpoint(checkpoint, weights=weights, device=torch_device)
    model.eval()
    step = int(model.config.view_side // 2)
    max_side = max_crop_side_vox(float(spacing_um))
    if int(patch_side) > max_side:
        raise ValueError(f"patch_side {patch_side} exceeds 2.5 mm limit ({max_side} vox)")
    split = split_guard.load_split(split_guard.SPLIT_PATH, labels_path=split_guard.LABELS_PATH, verify_hashes=True)
    points, labels = load_partition_samples("validation", split_guard.SPLIT_PATH, split_guard.LABELS_PATH, split=split)
    if len(points) != EXPECTED_POINTS:
        raise RuntimeError(f"validation points {len(points)} != {EXPECTED_POINTS}")
    voxel = np.floor(points).astype(np.int64)
    keys = (voxel // int(patch_side)).astype(np.int64)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    if len(unique_keys) != EXPECTED_TILES:
        raise RuntimeError(f"validation tiles {len(unique_keys)} != {EXPECTED_TILES}")
    scores_full = np.full(len(labels), np.nan, dtype=np.float32)
    volume = open_volume(URL, 0, cache_dir=str(cache_dir) if cache_dir is not None else None, cache_max_gb=cache_max_gb)
    try:
        if any(int(patch_side) > int(s) for s in volume.shape):
            raise ValueError(f"patch_side {patch_side} exceeds volume shape {volume.shape}")
        use_autocast = torch_device.type == "cuda"
        for tile_i in range(len(unique_keys)):
            key = unique_keys[tile_i]
            origin = np.minimum(key * int(patch_side), np.asarray(volume.shape, dtype=np.int64) - int(patch_side))
            origin = np.maximum(origin, 0)
            bbox = (
                int(origin[0]), int(origin[1]), int(origin[2]),
                int(origin[0] + patch_side), int(origin[1] + patch_side), int(origin[2] + patch_side),
            )
            idx = np.flatnonzero(inverse == tile_i)
            local_voxel = voxel[idx] - origin
            if ((local_voxel < 0) | (local_voxel >= int(patch_side))).any():
                raise RuntimeError(f"tile {key.tolist()} crop missed its labeled points")
            crop_view = CroppedVolumeView(volume, bbox)
            volume.prefetch_bbox(bbox)
            with torch.inference_mode():
                prob_DHW = infer_bbox(
                    model, crop_view,
                    (0, 0, 0, int(patch_side), int(patch_side), int(patch_side)),
                    batch_size=int(batch_size), step=step, device=torch_device,
                    use_autocast=use_autocast, output_stride=1, spacing_um=float(spacing_um),
                )
            probs = prob_DHW[local_voxel[:, 0], local_voxel[:, 1], local_voxel[:, 2]].astype(np.float32)
            scores_full[idx] = probs
    finally:
        close = getattr(volume, "close", None)
        if callable(close):
            close()
    if not np.isfinite(scores_full).all():
        raise RuntimeError(f"{arm} seed {seed}: {int((~np.isfinite(scores_full)).sum())} non-finite predictions")
    y_true = np.asarray(labels, dtype=np.uint8)
    val_path = run_dir / "validation_eval.json"
    meta = {
        "schema": "r4-val-score-cache-v1",
        "arm": arm,
        "seed": int(seed),
        "partition": "validation",
        "scroll": EXPECTED_SCROLL,
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint),
        "validation_path": str(val_path.resolve()) if val_path.is_file() else None,
        "validation_sha256": sha256_file(val_path) if val_path.is_file() else None,
        "volume_url": URL,
        "spacing_um": float(spacing_um),
        "patch_side_vox": int(patch_side),
        "model_view_side": int(model.config.view_side),
        "weights": weights,
        "weights_argument": weights,
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pherc0139_evaluated": False,
        "holdout_evaluated": False,
    }
    out_dir = scores_dir_for(root, arm, scores_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"seed_{seed}.npz"
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    point_indices = np.arange(len(y_true), dtype=np.int64)
    with tmp_path.open("wb") as handle:
        np.savez_compressed(
            handle,
            point_indices=point_indices,
            y_true=y_true,
            scores=scores_full.astype(np.float32),
            voxel_zyx=voxel.astype(np.int64),
            meta_json=np.array(json.dumps(meta)),
        )
    tmp_path.replace(out_path)
    meta["points"] = int(len(y_true))
    meta["positive_points"] = int(y_true.sum())
    meta["negative_points"] = int(len(y_true) - int(y_true.sum()))
    meta["tiles_evaluated"] = int(len(unique_keys))
    meta["cache_path"] = str(out_path.resolve())
    meta["cache_sha256"] = sha256_file(out_path)
    return meta


def check_no_active_training() -> tuple[bool, list[str]]:
    """Fail closed if a training/pipeline/eval process is still active."""
    try:
        import r4_1_preflight as pf
        ok, busy = pf.process_check()
    except Exception as exc:  # noqa: BLE001
        return False, [f"process check unavailable: {exc!r}"]
    if not ok:
        return False, busy
    if busy:
        return False, busy
    return True, []


def reusable_cache_errors(path: Path, *, arm: str, seed: int, root: Path) -> tuple[dict[str, Any] | None, list[str]]:
    """An existing cache may be reused only if it matches checkpoint, validation_eval and metrics."""
    entry, errors = load_cache(path, arm=arm, seed=seed, expected_points=EXPECTED_POINTS, require_meta=True)
    if entry is None:
        return None, errors
    ckpt_path = root / f"seed_{seed}" / "checkpoint-2000.pt"
    if not ckpt_path.is_file():
        errors.append(f"{arm} seed {seed}: missing checkpoint {ckpt_path}")
    elif entry["meta"].get("checkpoint_sha256") != sha256_file(ckpt_path):
        errors.append(f"{arm} seed {seed}: existing cache checkpoint_sha256 mismatch")
    errors.extend(verify_cache_against_validation_eval(entry, arm, seed, root))
    return (entry if not errors else None), errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired spatial block bootstrap R4.1 vs R4.0 (PHerc1667 validation only).")
    parser.add_argument("--r4-0-root", type=Path, default=DEFAULT_R4_0_ROOT)
    parser.add_argument("--r4-1-root", type=Path, default=DEFAULT_R4_1_ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_OUT_MD)
    parser.add_argument("--draws", type=int, default=EXPECTED_DRAWS)
    parser.add_argument("--bootstrap-seed", type=int, default=EXPECTED_BOOTSTRAP_SEED)
    parser.add_argument("--score", action="store_true", help="Run GPU scoring of 6 checkpoints AFTER R4.1 PIPELINE_DONE")
    parser.add_argument("--overwrite-scores", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--cache-max-gb", type=float, default=50.0)
    parser.add_argument(
        "--scores-root", type=Path, default=None,
        help="Optional external root for aligned score caches: <scores-root>/{r4_0,r4_1}/seed_<S>.npz; default <arm-root>/val_scores",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    seeds = tuple(int(s) for s in args.seeds)
    if seeds != DEFAULT_SEEDS:
        print(json.dumps({"status": "PAIRED_BOOTSTRAP_BLOCKED", "errors": [f"frozen protocol requires seeds {list(DEFAULT_SEEDS)}"]}, indent=2))
        return 2
    roots = {"r4_0": args.r4_0_root.expanduser().resolve(), "r4_1": args.r4_1_root.expanduser().resolve()}
    scores_root = args.scores_root.expanduser().resolve() if args.scores_root is not None else None
    if int(args.draws) < 1 or int(args.bootstrap_seed) < 0:
        print(json.dumps({"status": "PAIRED_BOOTSTRAP_BLOCKED", "errors": ["--draws must be >= 1 and --bootstrap-seed must be >= 0"]}, indent=2))
        return 2
    if args.score:
        for arm in ("r4_0", "r4_1"):
            done, status = _status_done(roots[arm])
            if not done:
                print(json.dumps({"status": "PAIRED_BOOTSTRAP_BLOCKED", "errors": [f"{arm}: pipeline_status not PIPELINE_DONE ({status!r}); scoring refused"]}, indent=2))
                return 2
        if args.dry_run:
            print(json.dumps({"status": "PAIRED_BOOTSTRAP_SCORE_DRY_RUN", "would_score": [
                str(roots[arm] / f"seed_{s}" / "checkpoint-2000.pt") for arm in ("r4_0", "r4_1") for s in seeds
            ], "scores_root": str(scores_root) if scores_root is not None else None,
              "partition": "validation", "pherc0139_evaluated": False}, indent=2))
            return 0
        idle, busy = check_no_active_training()
        if not idle:
            print(json.dumps({"status": "PAIRED_BOOTSTRAP_BLOCKED", "errors": ["active training/pipeline process detected; scoring refused"], "busy": busy}, indent=2, ensure_ascii=False))
            return 2
        metas = []
        reuse_errors: list[str] = []
        for arm in ("r4_0", "r4_1"):
            cache_dir = (args.cache_dir or (roots[arm] / "cache_val")).expanduser().resolve()
            for seed in seeds:
                out_path = scores_dir_for(roots[arm], arm, scores_root) / f"seed_{seed}.npz"
                if out_path.is_file() and not args.overwrite_scores:
                    entry, errs = reusable_cache_errors(out_path, arm=arm, seed=seed, root=roots[arm])
                    if entry is None:
                        reuse_errors.extend(errs)
                        continue
                    metas.append({"arm": arm, "seed": seed, "cache_path": str(out_path), "reused": True})
                    continue
                cache_dir.mkdir(parents=True, exist_ok=True)
                metas.append(score_validation_cache(
                    arm=arm, seed=seed, root=roots[arm], device=args.device,
                    batch_size=args.batch_size, cache_dir=cache_dir, cache_max_gb=args.cache_max_gb,
                    scores_root=scores_root,
                ))
        if reuse_errors:
            print(json.dumps({"status": "PAIRED_BOOTSTRAP_BLOCKED", "errors": reuse_errors}, indent=2, ensure_ascii=False))
            return 2
        print(json.dumps({"status": "PAIRED_BOOTSTRAP_SCORES_DONE", "scores": metas, "next_step": "run r4_paired_block_bootstrap.py without --score in a fresh CPU-only process"}, indent=2, ensure_ascii=False))
        return 0
    if "torch" in sys.modules:
        print(json.dumps({"status": "PAIRED_BOOTSTRAP_BLOCKED", "errors": ["torch was imported in the CPU-only analysis process; run analysis without --score"]}, indent=2))
        return 2
    caches, errors, hashes = load_real_caches(roots["r4_0"], roots["r4_1"], seeds, scores_root=scores_root)
    if errors:
        print(json.dumps({"status": "PAIRED_BOOTSTRAP_BLOCKED", "ready": False, "errors": errors,
                          "pherc0139_evaluated": False, "holdout_evaluated": False}, indent=2, ensure_ascii=False))
        return 2
    if args.dry_run:
        print(json.dumps({"status": "PAIRED_BOOTSTRAP_DRY_RUN_READY", "caches_verified": True,
                          "cache_sha256": hashes, "pherc0139_evaluated": False}, indent=2))
        return 0
    result = paired_block_bootstrap(caches, seeds=seeds, draws=int(args.draws), bootstrap_seed=int(args.bootstrap_seed),
                                    require_meta=True)
    result["cache_sha256"] = {arm: {s: (v.get("cache_sha256") if v else None) for s, v in hashes[arm].items()} for arm in hashes}
    result["validation_sha256"] = {arm: {s: (v.get("validation_sha256") if v else None) for s, v in hashes[arm].items()} for arm in hashes}
    result["inputs"] = {
        "r4_0_root": str(roots["r4_0"]),
        "r4_1_root": str(roots["r4_1"]),
        "scores_root": str(scores_root) if scores_root is not None else None,
    }
    result["torch_imported"] = False
    out_json = args.out_json.expanduser().resolve()
    out_md = args.out_md.expanduser().resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    json_tmp = out_json.with_name(out_json.name + ".tmp")
    md_tmp = out_md.with_name(out_md.name + ".tmp")
    json_tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    md_tmp.write_text(render_md(result), encoding="utf-8")
    json_tmp.replace(out_json)
    md_tmp.replace(out_md)
    print(json.dumps({"status": result["status"], "verdict": result["verdict"],
                      "paired_bootstrap_confirmed": result["paired_bootstrap_confirmed"],
                      "out_json": str(out_json), "out_md": str(out_md),
                      "pherc0139_evaluated": False}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
