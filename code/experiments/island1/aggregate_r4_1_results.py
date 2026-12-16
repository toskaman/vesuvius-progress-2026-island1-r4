#!/usr/bin/env python3
"""Aggregate the frozen 3-seed R4.1 PHerc1667 validation results.

Reads only local result files. Never opens PHerc1667 or PHerc0139 volumes and
never calls the holdout evaluator. Fails closed unless all 3 seeds have a
complete 1891-tile internal validation (`EVAL_PASS` / `R4_VALIDATION_PASS`),
unless `--allow-incomplete` is explicitly passed for a progress snapshot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

from r4_updates_audit import audit_updates_jsonl, safe_int

DEFAULT_ROOT = Path("G:/Papyrus/data/cycle4/r4_1")
DEFAULT_SEEDS = (13, 27, 42)
DEFAULT_MD = Path("G:/Papyrus/wt-island1/experiments/island1/R4_1_3SEED_RESULTS.md")
EXPECTED_TILES = 1891
EXPECTED_POINTS = 158385
EXPECTED_UPDATES = 2000
EXPECTED_MODE = "r4.1"
EXPECTED_SCROLL = "PHerc1667"
EXPECTED_TRAIN_ROWS = 11157
EXPECTED_TRAIN_POINTS = 104395906
EXPECTED_VAL_ROWS = 1119
EXPECTED_VAL_POINTS = 158385
EXPECTED_PATCH_SIDE = 128
EXPECTED_BOOTSTRAP_DRAWS = 1000
EXPECTED_BLOCK_SIDE_VOX = 1043
EXPECTED_BOOTSTRAP_SEED = 13
EXPECTED_N_BLOCKS = 229
EXPECTED_POSITIVE_POINTS = 63249
EXPECTED_NEGATIVE_POINTS = 95136
EXPECTED_BATCH_SIZE = 4
EXPECTED_VIEW_SIDE = 96
EXPECTED_LR = 0.0003
EXPECTED_SPACING_UM = 2.399
EXPECTED_STANDARDIZATION = "view"
EXPECTED_SPLIT_SHA256 = "5cc98c0de7af76fcb113c55344efd0d8273d3af345ecf56e1a9bb782e866ca3f"
EXPECTED_LABELS_SHA256 = "098b0d98e6b652981e8cdae2795c5b75bc110f7a241aed88d0797204790b4a35"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name}: non-finite value {value!r}")
    return out


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _is_close(value: Any, expected: float, tol: float = 1e-6) -> bool:
    try:
        return abs(float(value) - expected) <= tol
    except (TypeError, ValueError):
        return False


def updates_diagnostics(run_dir: Path, expected_updates: int) -> tuple[dict[str, Any], list[str]]:
    """Audit updates.jsonl, tolerating legal resume boundaries and using last-wins per update."""
    rec, errors = audit_updates_jsonl(run_dir / "updates.jsonl", expected_updates)
    return rec, [f"{run_dir.name}: {error}" for error in errors]


def load_seed(
    root: Path, seed: int, expected_tiles: int, expected_points: int, expected_updates: int
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    run_dir = root / f"seed_{seed}"
    metrics_path = run_dir / "r4_metrics.json"
    val_path = run_dir / "validation_eval.json"
    if not metrics_path.is_file():
        return None, [f"seed {seed}: missing {metrics_path}"]
    if not val_path.is_file():
        return None, [f"seed {seed}: missing {val_path}"]
    try:
        metrics = read_json(metrics_path)
        val = read_json(val_path)
    except Exception as exc:  # noqa: BLE001
        return None, [f"seed {seed}: invalid JSON ({exc})"]

    if int(metrics.get("seed", -1)) != int(seed):
        errors.append(f"seed {seed}: metrics seed mismatch {metrics.get('seed')!r}")
    if metrics.get("mode") != EXPECTED_MODE:
        errors.append(f"seed {seed}: mode {metrics.get('mode')!r} != {EXPECTED_MODE}")
    split_report = metrics.get("split_report") or {}
    if split_report.get("pherc0139_in_train_or_val") is not False:
        errors.append(f"seed {seed}: split_report does not assert zero PHerc0139")
    if split_report.get("paris4_in_train_or_val") is not False:
        errors.append(f"seed {seed}: split_report does not assert zero Paris4")
    if sorted(split_report.get("train", {}).get("scrolls", [])) != [EXPECTED_SCROLL]:
        errors.append(f"seed {seed}: unexpected train scrolls")
    if sorted(split_report.get("validation", {}).get("scrolls", [])) != [EXPECTED_SCROLL]:
        errors.append(f"seed {seed}: unexpected validation scrolls")
    if split_report.get("mode") != EXPECTED_MODE:
        errors.append(f"seed {seed}: split_report mode {split_report.get('mode')!r} != {EXPECTED_MODE}")
    if split_report.get("split_sha256") != EXPECTED_SPLIT_SHA256:
        errors.append(f"seed {seed}: split SHA-256 mismatch")
    if split_report.get("labels_sha256") != EXPECTED_LABELS_SHA256:
        errors.append(f"seed {seed}: labels SHA-256 mismatch")
    if int(split_report.get("train", {}).get("rows", -1)) != EXPECTED_TRAIN_ROWS:
        errors.append(f"seed {seed}: train rows {split_report.get('train', {}).get('rows')!r} != {EXPECTED_TRAIN_ROWS}")
    if int(split_report.get("train", {}).get("points", -1)) != EXPECTED_TRAIN_POINTS:
        errors.append(f"seed {seed}: train points {split_report.get('train', {}).get('points')!r} != {EXPECTED_TRAIN_POINTS}")
    if int(split_report.get("validation", {}).get("rows", -1)) != EXPECTED_VAL_ROWS:
        errors.append(f"seed {seed}: validation rows {split_report.get('validation', {}).get('rows')!r} != {EXPECTED_VAL_ROWS}")
    if safe_int(split_report.get("validation", {}).get("points"), -1) != int(expected_points):
        errors.append(f"seed {seed}: validation points {split_report.get('validation', {}).get('points')!r} != {expected_points}")
    if split_report.get("streamed_r4_1") is not True:
        errors.append(f"seed {seed}: split_report.streamed_r4_1 is not true")
    if split_report.get("compact_cells") is not True:
        errors.append(f"seed {seed}: split_report.compact_cells is not true")
    for key, expected in (("batch_size", EXPECTED_BATCH_SIZE), ("view_side", EXPECTED_VIEW_SIDE)):
        if safe_int(metrics.get(key), -1) != expected:
            errors.append(f"seed {seed}: {key} {metrics.get(key)!r} != {expected}")
    if not _is_close(metrics.get("learning_rate"), EXPECTED_LR):
        errors.append(f"seed {seed}: learning_rate {metrics.get('learning_rate')!r} != {EXPECTED_LR}")
    if not _is_close(metrics.get("spacing_um"), EXPECTED_SPACING_UM):
        errors.append(f"seed {seed}: spacing_um {metrics.get('spacing_um')!r} != {EXPECTED_SPACING_UM}")
    if metrics.get("standardization") != EXPECTED_STANDARDIZATION:
        errors.append(f"seed {seed}: standardization {metrics.get('standardization')!r} != {EXPECTED_STANDARDIZATION}")

    if val.get("partition") != "validation" or val.get("scroll") != EXPECTED_SCROLL:
        errors.append(f"seed {seed}: validation must be PHerc1667 internal validation")
    if val.get("seed_only") is not True:
        errors.append(f"seed {seed}: validation is not seed-only")
    if val.get("partial") is not False:
        errors.append(f"seed {seed}: validation is still partial")
    tiles_eval = int(val.get("tiles_evaluated", -1))
    tiles_total = int(val.get("tiles_total", -1))
    if not (tiles_eval == tiles_total == int(expected_tiles)):
        errors.append(
            f"seed {seed}: tiles {tiles_eval}/{tiles_total}, expected {expected_tiles}/{expected_tiles}"
        )
    if val.get("points_total") != val.get("points_scored"):
        errors.append(
            f"seed {seed}: points scored {val.get('points_scored')} != total {val.get('points_total')}"
        )
    if int(val.get("points_scored", -1)) != int(expected_points):
        errors.append(
            f"seed {seed}: points scored {val.get('points_scored')} != expected {expected_points}"
        )
    if int(metrics.get("updates", -1)) != int(expected_updates):
        errors.append(
            f"seed {seed}: updates {metrics.get('updates')} != expected {expected_updates}"
        )
    if int(val.get("positive_points", 0)) + int(val.get("negative_points", 0)) != int(val.get("points_scored", -1)):
        errors.append(f"seed {seed}: positive+negative points != points_scored")
    if int(val.get("positive_points", -1)) != EXPECTED_POSITIVE_POINTS:
        errors.append(f"seed {seed}: positive_points {val.get('positive_points')!r} != {EXPECTED_POSITIVE_POINTS}")
    if int(val.get("negative_points", -1)) != EXPECTED_NEGATIVE_POINTS:
        errors.append(f"seed {seed}: negative_points {val.get('negative_points')!r} != {EXPECTED_NEGATIVE_POINTS}")
    if not _is_close(val.get("spacing_um"), EXPECTED_SPACING_UM):
        errors.append(f"seed {seed}: validation spacing_um {val.get('spacing_um')!r} != {EXPECTED_SPACING_UM}")
    if val.get("strict_crop_view") != "CroppedVolumeView":
        errors.append(f"seed {seed}: strict_crop_view {val.get('strict_crop_view')!r} != CroppedVolumeView")
    volume_url = str(val.get("volume_url", ""))
    if "PHerc1667" not in volume_url or "PHerc0139" in volume_url or "Paris4" in volume_url:
        errors.append(f"seed {seed}: unexpected volume_url {volume_url!r}")
    if safe_int(val.get("model_view_side"), -1) != EXPECTED_VIEW_SIDE:
        errors.append(f"seed {seed}: model_view_side {val.get('model_view_side')!r} != {EXPECTED_VIEW_SIDE}")
    if safe_int(val.get("max_crop_side_vox"), -1) != 1042:
        errors.append(f"seed {seed}: max_crop_side_vox {val.get('max_crop_side_vox')!r} != 1042")
    expected_checkpoint = (run_dir / f"checkpoint-{expected_updates}.pt").resolve()
    checkpoint_path = Path(str(val.get("checkpoint", ""))).resolve()
    if checkpoint_path != expected_checkpoint:
        errors.append(f"seed {seed}: checkpoint path {checkpoint_path} != {expected_checkpoint}")
    metrics_status = metrics.get("status")
    validation_status = val.get("status")
    if metrics_status != "R4_VALIDATION_PASS":
        errors.append(f"seed {seed}: metrics status {metrics_status!r} != R4_VALIDATION_PASS")
    if validation_status != "EVAL_PASS":
        errors.append(f"seed {seed}: validation status {validation_status!r} != EVAL_PASS")
    if not bool(metrics.get("vram_pass")):
        errors.append(f"seed {seed}: VRAM gate failed")
    if int(val.get("patch_side_vox", -1)) != EXPECTED_PATCH_SIDE:
        errors.append(f"seed {seed}: validation patch_side_vox {val.get('patch_side_vox')!r} != {EXPECTED_PATCH_SIDE}")
    boot_raw = val.get("block_bootstrap") or {}
    if int(boot_raw.get("draws", -1)) != EXPECTED_BOOTSTRAP_DRAWS:
        errors.append(f"seed {seed}: bootstrap draws {boot_raw.get('draws')!r} != {EXPECTED_BOOTSTRAP_DRAWS}")
    if int(boot_raw.get("seed", -1)) != EXPECTED_BOOTSTRAP_SEED:
        errors.append(f"seed {seed}: bootstrap seed {boot_raw.get('seed')!r} != {EXPECTED_BOOTSTRAP_SEED}")
    if int(boot_raw.get("block_side_vox", -1)) != EXPECTED_BLOCK_SIDE_VOX:
        errors.append(f"seed {seed}: bootstrap block_side_vox {boot_raw.get('block_side_vox')!r} != {EXPECTED_BLOCK_SIDE_VOX}")
    if int(boot_raw.get("n_blocks", -1)) != EXPECTED_N_BLOCKS:
        errors.append(f"seed {seed}: bootstrap n_blocks {boot_raw.get('n_blocks')!r} != {EXPECTED_N_BLOCKS}")
    tiles = val.get("tiles")
    if not isinstance(tiles, list) or len(tiles) != int(expected_tiles):
        errors.append(f"seed {seed}: tiles list length {len(tiles) if isinstance(tiles, list) else None} != {expected_tiles}")
    else:
        tile_keys: list[tuple[int, int, int]] = []
        sum_points = 0
        sum_finite = 0
        for tile in tiles:
            key = tile.get("tile_key_zyx") if isinstance(tile, dict) else None
            if not isinstance(key, list) or len(key) != 3:
                errors.append(f"seed {seed}: malformed tile key {key!r}")
                continue
            tile_keys.append((int(key[0]), int(key[1]), int(key[2])))
            sum_points += int(tile.get("points", 0))
            sum_finite += int(tile.get("finite", 0))
        if len(set(tile_keys)) != int(expected_tiles):
            errors.append(f"seed {seed}: duplicate tile keys ({len(set(tile_keys))})")
        if sum_points != int(expected_points):
            errors.append(f"seed {seed}: sum tile points {sum_points} != {expected_points}")
        if sum_finite != int(expected_points):
            errors.append(f"seed {seed}: sum tile finite {sum_finite} != {expected_points}")
    updates_rec, updates_errors = updates_diagnostics(run_dir, expected_updates)
    errors.extend(updates_errors)

    try:
        m = val["metrics"]
        boot = val["block_bootstrap"]
        ap = finite_number(m["average_precision"], "average_precision")
        f05 = finite_number(m["best_f0_5"], "best_f0_5")
        f05_fixed = finite_number(m.get("f0_5_at_0_5"), "f0_5_at_0_5")
        thr = finite_number(m.get("best_f0_5_threshold"), "best_f0_5_threshold")
        ap_ci = [finite_number(boot["average_precision"]["ci95_low"], "ap_ci_low"), finite_number(boot["average_precision"]["ci95_high"], "ap_ci_high")]
        f_ci = [finite_number(boot["best_f0_5"]["ci95_low"], "f_ci_low"), finite_number(boot["best_f0_5"]["ci95_high"], "f_ci_high")]
        n_blocks = int(boot["n_blocks"])
        finite_draws = {
            "average_precision": int(boot["average_precision"].get("finite_draws", -1)),
            "best_f0_5": int(boot["best_f0_5"].get("finite_draws", -1)),
        }
        for key, draws in finite_draws.items():
            if draws != EXPECTED_BOOTSTRAP_DRAWS:
                errors.append(f"seed {seed}: bootstrap {key} finite_draws {draws} != {EXPECTED_BOOTSTRAP_DRAWS}")
    except Exception as exc:  # noqa: BLE001
        return None, errors + [f"seed {seed}: invalid metrics ({exc})"]

    record = {
        "seed": int(seed),
        "metrics_path": str(metrics_path),
        "metrics_sha256": sha256_file(metrics_path),
        "validation_path": str(val_path),
        "validation_sha256": sha256_file(val_path),
        "status": metrics_status,
        "validation_status": validation_status,
        "tiles_evaluated": tiles_eval,
        "tiles_total": tiles_total,
        "points_scored": int(val.get("points_scored", 0)),
        "points_total": int(val.get("points_total", 0)),
        "positive_points": int(val.get("positive_points", 0)),
        "negative_points": int(val.get("negative_points", 0)),
        "patch_side_vox": int(val.get("patch_side_vox", 0)),
        "max_crop_side_vox": int(val.get("max_crop_side_vox", 0)),
        "block_side_vox": int(val["block_bootstrap"].get("block_side_vox", 0)),
        "n_blocks": n_blocks,
        "average_precision": ap,
        "average_precision_ci95": ap_ci,
        "best_f0_5": f05,
        "best_f0_5_ci95": f_ci,
        "best_f0_5_threshold": thr,
        "f0_5_at_0_5": f05_fixed,
        "training_seconds": finite_number(metrics.get("training_seconds"), "training_seconds"),
        "peak_vram_allocated_gb": finite_number(metrics.get("peak_vram_allocated_gb"), "peak_vram_allocated_gb"),
        "peak_vram_reserved_gb": finite_number(metrics.get("peak_vram_reserved_gb"), "peak_vram_reserved_gb"),
        "gpu_total_used_peak_gb": finite_number(metrics.get("gpu_total_used_peak_gb"), "gpu_total_used_peak_gb"),
        "vram_pass": bool(metrics.get("vram_pass")),
        "learning_rate": metrics.get("learning_rate"),
        "updates": int(metrics.get("updates", 0)),
        "batch_size": int(metrics.get("batch_size", 0)),
        "view_side": int(metrics.get("view_side", 0)),
        "spacing_um": finite_number(metrics.get("spacing_um"), "spacing_um"),
        "standardization": metrics.get("standardization"),
        "bootstrap_draws": int(boot_raw.get("draws", 0)),
        "bootstrap_seed": int(boot_raw.get("seed", 0)),
        "finite_draws_average_precision": finite_draws["average_precision"],
        "finite_draws_best_f0_5": finite_draws["best_f0_5"],
        "resumed_from": metrics.get("resumed_from"),
        "training_seconds_reported": finite_number(metrics.get("training_seconds"), "training_seconds"),
        **updates_rec,
        "pherc0139_evaluated": False,
    }
    return record, errors


def mean_std(values: list[float]) -> dict[str, Any]:
    arr = [float(v) for v in values]
    if not arr:
        return {"n": 0, "mean": None, "std_sample": None, "min": None, "max": None}
    return {
        "n": len(arr),
        "mean": sum(arr) / len(arr),
        "std_sample": statistics.stdev(arr) if len(arr) > 1 else 0.0,
        "min": min(arr),
        "max": max(arr),
    }


def aggregate_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in (
        "average_precision",
        "best_f0_5",
        "f0_5_at_0_5",
        "best_f0_5_threshold",
        "training_seconds_reported",
        "effective_training_seconds",
        "gpu_total_used_peak_gb",
    ):
        out[key] = mean_std([r[key] for r in records if r.get(key) is not None])
    out["mean_of_per_seed_average_precision_ci95_low"] = mean_std([r["average_precision_ci95"][0] for r in records])
    out["mean_of_per_seed_average_precision_ci95_high"] = mean_std([r["average_precision_ci95"][1] for r in records])
    out["mean_of_per_seed_best_f0_5_ci95_low"] = mean_std([r["best_f0_5_ci95"][0] for r in records])
    out["mean_of_per_seed_best_f0_5_ci95_high"] = mean_std([r["best_f0_5_ci95"][1] for r in records])
    out["ci95_bound_aggregation_note"] = (
        "mean_of_per_seed_* are descriptive means of per-seed spatial bootstrap CI bounds; "
        "they are NOT a 95% CI for the 3-seed mean and must not be used for paired inference."
    )
    out["seeds"] = [r["seed"] for r in records]
    out["n_seeds"] = len(records)
    return out


def _fmt_sens_num(value: Any, digits: int = 5) -> str:
    try:
        v = float(value)
        if not math.isfinite(v):
            return "n/a"
        return f"{v:.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


def render_sensitivity_md(sensitivity: dict[str, Any], sensitivity_path: Path) -> list[str]:
    lines: list[str] = []
    per_patch = sensitivity.get("per_patch") or {}
    if not isinstance(per_patch, dict):
        per_patch = {}
    patches = " / ".join(sorted((str(k) for k in per_patch), key=lambda x: int(x) if x.isdigit() else 10**9))
    rule = sensitivity.get("selection_rule")
    lines.append(f"## Sensibilité secondaire — {rule} (patchs {patches or 'n/a'}, {sensitivity.get('requested_tiles')} tuiles fixes)")
    lines.append("")
    runs = sensitivity.get("runs") if isinstance(sensitivity.get("runs"), list) else []
    lines.append(f"- Statut : **{sensitivity.get('status')}** ({len(runs)} évaluations, {sensitivity.get('requested_tiles')} tuiles fixes, secondaire uniquement).")
    lines.append(f"- Sélection indépendante du modèle : `{rule}` (grille {sensitivity.get('tile_grid_vox')} vox).")
    for patch in sorted(per_patch, key=lambda x: int(x) if str(x).isdigit() else 10**9):
        entry = per_patch[patch] if isinstance(per_patch[patch], dict) else {}
        ap = entry.get("average_precision") if isinstance(entry.get("average_precision"), dict) else {}
        f = entry.get("best_f0_5") if isinstance(entry.get("best_f0_5"), dict) else {}
        seeds_list = entry.get("seeds") if isinstance(entry.get("seeds"), list) else []
        pts = sorted({int(r.get("points_scored", 0)) for r in seeds_list if isinstance(r, dict)})
        prev = sorted({_fmt_sens_num(r.get("tile_prevalence_mean"), 3) for r in seeds_list if isinstance(r, dict)})
        lines.append(
            f"- Patch {patch} : AP **{_fmt_sens_num(ap.get('mean'))} ± {_fmt_sens_num(ap.get('std_sample'))}**, "
            f"F0.5 **{_fmt_sens_num(f.get('mean'))} ± {_fmt_sens_num(f.get('std_sample'))}** "
            f"({entry.get('n_seeds')} seeds, {pts} points par évaluation, prévalence tuiles {prev})."
        )
    lines.append("- Résultat secondaire ; la validation principale reste patch 128 sur 1 891 tuiles.")
    lines.append(f"- PHerc0139 non évalué ; aucun holdout ouvert. Détail : `{sensitivity_path}`.")
    lines.append("")
    return lines


def render_markdown(summary: dict[str, Any], sensitivities: list[tuple[Path, dict[str, Any]]] | None = None) -> str:
    lines: list[str] = []
    lines.append("# R4.1 — résultats de validation 3 seeds (PHerc1667 interne, seed+grown)")
    lines.append("")
    lines.append(f"- Statut : **{summary['status']}**")
    lines.append(f"- Généré (UTC) : `{summary['generated_at_utc']}`")
    lines.append(f"- Mode : `{summary['mode']}` — seeds `{summary['seeds_expected']}`")
    lines.append("- Validation : PHerc1667 uniquement, partition interne `validation`, seed-only, patch 128, 1891 tuiles, bootstrap bloc 2,5 mm × 1000.")
    lines.append("- **PHerc0139 : non évalué, volume non ouvert.** Aucun Paris4.")
    lines.append("")
    lines.append("| Seed | Statut | Tuiles | AP | IC95 AP | F0.5 | IC95 F0.5 | F0.5@0.5 | Seuil | Points | Train s (reconst.) | VRAM Go |")
    lines.append("|---:|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|")
    for seed in summary["seeds_expected"]:
        rec = summary["per_seed"].get(str(seed))
        if rec is None:
            lines.append(f"| {seed} | MISSING | - | - | - | - | - | - | - | - | - | - |")
            continue
        ap_ci = rec["average_precision_ci95"]
        f_ci = rec["best_f0_5_ci95"]
        effective_s = rec.get("effective_training_seconds")
        train_s = effective_s if effective_s is not None else rec["training_seconds"]
        lines.append(
            f"| {seed} | {rec['status']} | {rec['tiles_evaluated']}/{rec['tiles_total']} | "
            f"{rec['average_precision']:.6f} | [{ap_ci[0]:.4f}; {ap_ci[1]:.4f}] | "
            f"{rec['best_f0_5']:.6f} | [{f_ci[0]:.4f}; {f_ci[1]:.4f}] | "
            f"{rec['f0_5_at_0_5']:.4f} | {rec['best_f0_5_threshold']:.4f} | "
            f"{rec['points_scored']} | {train_s:.1f} | {rec['gpu_total_used_peak_gb']:.2f} |"
        )
    lines.append("")
    lines.append("Note : Train s (reconst.) = somme des `total_seconds` de `updates.jsonl` ; le champ `training_seconds` de `r4_metrics.json` est la durée de la dernière session (0 lors d'une reprise validation-only). La VRAM rapportée peut refléter la validation dans ce cas.")
    lines.append("")
    if summary["aggregate"]:
        agg = summary["aggregate"]
        lines.append("## Agrégat 3 seeds (moyenne ± écart-type échantillon)")
        lines.append("")
        ap = agg["average_precision"]
        f = agg["best_f0_5"]
        lines.append(f"- AP : **{ap['mean']:.4f} ± {ap['std_sample']:.4f}** (min {ap['min']:.4f}, max {ap['max']:.4f})")
        lines.append(f"- F0.5 : **{f['mean']:.4f} ± {f['std_sample']:.4f}** (min {f['min']:.4f}, max {f['max']:.4f})")
        lines.append(f"- Seeds : {agg['n_seeds']} ; tuiles par seed : 1891/1891.")
    else:
        lines.append("## Agrégat 3 seeds")
        lines.append("")
        lines.append("Agrégat incomplet : toutes les seeds ne sont pas encore validées.")
    if summary["errors"]:
        lines.append("")
        lines.append("## Erreurs de validation")
        lines.append("")
        for err in summary["errors"]:
            lines.append(f"- {err}")
    lines.append("")
    lines.append("Rappel : ces scores sont une validation interne PHerc1667 pour sélection de modèle ; ils ne sont pas une évaluation holdout PHerc0139 et ne garantissent aucun prix.")
    lines.append("")
    if sensitivities:
        for sens_path, sens in sensitivities:
            lines.extend(render_sensitivity_md(sens, sens_path))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--expected-tiles", type=int, default=EXPECTED_TILES)
    parser.add_argument("--expected-points", type=int, default=EXPECTED_POINTS)
    parser.add_argument("--expected-updates", type=int, default=EXPECTED_UPDATES)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args(argv)

    root = args.root.expanduser().resolve()
    default_root = DEFAULT_ROOT.resolve()
    out_json = args.out_json.expanduser() if args.out_json else root / "r4_1_3seed_summary.json"
    out_md = args.out_md.expanduser() if args.out_md else (DEFAULT_MD if root == default_root else root / "R4_1_3SEED_RESULTS.md")
    per_seed: dict[str, Any] = {}
    errors: list[str] = []
    for seed in args.seeds:
        try:
            record, seed_errors = load_seed(root, seed, args.expected_tiles, args.expected_points, args.expected_updates)
        except Exception as exc:  # noqa: BLE001
            record, seed_errors = None, [f"seed {seed}: parser error ({exc})"]
        errors.extend(seed_errors)
        if record is not None:
            per_seed[str(seed)] = record
    missing = [s for s in args.seeds if str(s) not in per_seed]
    complete = len(per_seed) == len(args.seeds) and not errors
    sensitivities: list[tuple[Path, dict[str, Any]]] = []
    for sens_dir_name in ("sensitivity", "sensitivity_stratified"):
        sens_path = root / sens_dir_name / "sensitivity_summary.json"
        if not sens_path.is_file():
            continue
        try:
            sensitivity = read_json(sens_path)
            if not isinstance(sensitivity, dict):
                raise ValueError("summary is not a JSON object")
            if sensitivity.get("status") != "SECONDARY_SENSITIVITY_DONE":
                raise ValueError(f"status={sensitivity.get('status')!r}")
            if sensitivity.get("pherc0139_evaluated") is not False:
                raise ValueError("pherc0139_evaluated is not false")
            if sensitivity.get("scroll") != EXPECTED_SCROLL:
                raise ValueError(f"scroll={sensitivity.get('scroll')!r}")
            sensitivities.append((sens_path.resolve(), sensitivity))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"secondary sensitivity {sens_path} invalid: {exc}")
            complete = False
    summary: dict[str, Any] = {
        "schema": "r4-1-3seed-summary-v2",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "root": str(root),
        "mode": EXPECTED_MODE,
        "seeds_expected": [int(s) for s in args.seeds],
        "missing_seeds": missing,
        "complete": complete,
        "status": "COMPLETE_3SEED" if complete else "INCOMPLETE",
        "expected_tiles": int(args.expected_tiles),
        "expected_train_rows": EXPECTED_TRAIN_ROWS,
        "expected_train_points": EXPECTED_TRAIN_POINTS,
        "training_data": "PHerc1667 train_seed (5081 rows / 776978 points) + train_grown (6076 rows / 103618928 points)",
        "expected_validation_rows": EXPECTED_VAL_ROWS,
        "expected_validation_points": EXPECTED_VAL_POINTS,
        "expected_patch_side_vox": EXPECTED_PATCH_SIDE,
        "expected_bootstrap_draws": EXPECTED_BOOTSTRAP_DRAWS,
        "expected_bootstrap_seed": EXPECTED_BOOTSTRAP_SEED,
        "expected_block_side_vox": EXPECTED_BLOCK_SIDE_VOX,
        "expected_n_blocks": EXPECTED_N_BLOCKS,
        "expected_positive_points": EXPECTED_POSITIVE_POINTS,
        "expected_negative_points": EXPECTED_NEGATIVE_POINTS,
        "validation_partition": "validation",
        "validation_scroll": EXPECTED_SCROLL,
        "pherc0139_evaluated": False,
        "holdout_evaluated": False,
        "per_seed": per_seed,
        "aggregate": aggregate_records(list(per_seed.values())) if complete else None,
        "secondary_sensitivity_paths": [str(p) for p, _ in sensitivities],
        "secondary_sensitivity_statuses": [s.get("status") for _, s in sensitivities],
        "errors": errors,
    }
    if complete or args.allow_incomplete:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        json_tmp = out_json.with_name(out_json.name + ".tmp")
        md_tmp = out_md.with_name(out_md.name + ".tmp")
        json_tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        md_tmp.write_text(render_markdown(summary, sensitivities=sensitivities), encoding="utf-8")
        json_tmp.replace(out_json)
        md_tmp.replace(out_md)
    print(json.dumps({
        "status": summary["status"],
        "complete": complete,
        "seeds_loaded": sorted(per_seed),
        "missing_seeds": missing,
        "error_count": len(errors),
        "written": bool(complete or args.allow_incomplete),
        "out_json": str(out_json) if (complete or args.allow_incomplete) else None,
        "out_md": str(out_md) if (complete or args.allow_incomplete) else None,
    }, indent=2))
    if not complete and not args.allow_incomplete:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
