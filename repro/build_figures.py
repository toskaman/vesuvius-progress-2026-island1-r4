#!/usr/bin/env python3
"""Regenerate aggregate SVG figures from sanitized public result JSON only.

No raw scans, patches, labels, predictions or per-point scores are used or
written. Pure Python standard library; deterministic SVG output.
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

RELEASE_ROOT = Path(__file__).resolve().parents[1]
RESULTS = RELEASE_ROOT / "results"
FIGURES = RESULTS / "figures"


def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}">',
        f'<title>{esc(title)}</title>',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Segoe UI,Arial,Helvetica,sans-serif;fill:#1f2937}.title{font-size:22px;font-weight:700}.sub{font-size:13px;fill:#4b5563}.label{font-size:13px}.small{font-size:11px;fill:#6b7280}.val{font-size:12px;font-weight:600}.axis{stroke:#9ca3af;stroke-width:1}.grid{stroke:#e5e7eb;stroke-width:1}.caveat{font-size:12px;fill:#991b1b;font-weight:600}</style>',
    ]


def make_validation_svg(summary: dict[str, Any]) -> str:
    w, h = 980, 520
    parts = svg_header(w, h, "R4.0 internal PHerc1667 validation, 3 seeds")
    parts.append('<text x="32" y="38" class="title">R4.0 seed-only 3D ink detector — internal PHerc1667 validation</text>')
    parts.append('<text x="32" y="60" class="sub">1,891 tiles · 158,385 labeled points · patch 128 vox (0.307 mm) · 3 seeds (13, 27, 42) · bars: per-seed score, whiskers: 95% spatial block-bootstrap CI</text>')

    seeds = ["13", "27", "42"]
    colors = {"13": "#2563eb", "27": "#0f766e", "42": "#b45309"}
    panels = [
        ("average_precision", "Average precision (AP)", 32.0, "average_precision_ci95", "AP"),
        ("best_f0_5", "Best F0.5", 510.0, "best_f0_5_ci95", "F0.5"),
    ]
    y_zero, y_max = 400.0, 0.62
    def y_of(value: float) -> float:
        return y_zero - (float(value) / y_max) * 285.0

    for metric_key, panel_title, x0, ci_key, short in panels:
        parts.append(f'<text x="{x0}" y="102" class="label" font-weight="700">{esc(panel_title)}</text>')
        plot_x, plot_w = x0 + 42.0, 360.0
        # grid + y labels
        for tick in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            y = y_of(tick)
            parts.append(f'<line x1="{plot_x:.1f}" y1="{y:.1f}" x2="{plot_x + plot_w:.1f}" y2="{y:.1f}" class="grid"/>')
            parts.append(f'<text x="{plot_x - 8:.1f}" y="{y + 4:.1f}" text-anchor="end" class="small">{tick:.1f}</text>')
        parts.append(f'<line x1="{plot_x:.1f}" y1="{y_zero:.1f}" x2="{plot_x + plot_w:.1f}" y2="{y_zero:.1f}" class="axis"/>')
        group_w = plot_w / 3.0
        for i, seed in enumerate(seeds):
            rec = summary["per_seed"][seed]
            value = float(rec["metrics"][metric_key])
            ci = rec["metrics"][ci_key]
            cx = plot_x + group_w * (i + 0.5)
            bar_w = 52.0
            top = y_of(value)
            parts.append(f'<rect x="{cx - bar_w / 2:.1f}" y="{top:.1f}" width="{bar_w:.1f}" height="{y_zero - top:.1f}" rx="4" fill="{colors[seed]}" opacity="0.88"/>')
            lo, hi = float(ci[0]), float(ci[1])
            ylo, yhi = y_of(lo), y_of(hi)
            parts.append(f'<line x1="{cx:.1f}" y1="{ylo:.1f}" x2="{cx:.1f}" y2="{yhi:.1f}" stroke="#111827" stroke-width="1.5"/>')
            for yy in (ylo, yhi):
                parts.append(f'<line x1="{cx - 7:.1f}" y1="{yy:.1f}" x2="{cx + 7:.1f}" y2="{yy:.1f}" stroke="#111827" stroke-width="1.5"/>')
            parts.append(f'<text x="{cx:.1f}" y="{top - 9:.1f}" text-anchor="middle" class="val">{value:.3f}</text>')
            parts.append(f'<text x="{cx:.1f}" y="{y_zero + 20:.1f}" text-anchor="middle" class="label">seed {seed}</text>')
            parts.append(f'<text x="{cx:.1f}" y="{y_zero + 36:.1f}" text-anchor="middle" class="small">[{lo:.3f}, {hi:.3f}]</text>')
        agg = summary["aggregate"][metric_key]
        mean_v = float(agg["mean"])
        ymean = y_of(mean_v)
        parts.append(f'<line x1="{plot_x:.1f}" y1="{ymean:.1f}" x2="{plot_x + plot_w:.1f}" y2="{ymean:.1f}" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="7 5"/>')
        parts.append(f'<text x="{plot_x + plot_w - 2:.1f}" y="{ymean - 7:.1f}" text-anchor="end" class="small" fill="#b91c1c">mean {mean_v:.4f} ± {float(agg["std_sample"]):.4f} (sample std, n=3)</text>')
        parts.append(f'<text x="{x0}" y="465" class="small">Whiskers: per-seed spatial block bootstrap (1,000 draws, seed 13, 2.5 mm blocks, 229 blocks).</text>')

    parts.append('<line x1="32" y1="480" x2="948" y2="480" class="axis"/>')
    parts.append('<text x="32" y="501" class="caveat">INTERNAL VALIDATION ONLY — not PHerc0139 holdout, not cross-scroll, and no readable-text claim.</text>')
    parts.append('<text x="32" y="516" class="small">Source: results/r4_0_3seed_summary.json. Secondary top-ink patch-size sensitivity is shown separately and is not comparable.</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def make_sensitivity_svg(sens: dict[str, Any]) -> str:
    w, h = 840, 470
    parts = svg_header(w, h, "R4.0 secondary patch-size sensitivity (top-ink tiles)")
    parts.append('<text x="32" y="38" class="title">Secondary sensitivity — patch 256 vs 512</text>')
    parts.append('<text x="32" y="60" class="sub">Same 32 tiles selected by top ink on a 256-vox grid · 14,996 labeled points per evaluation · 3 seeds</text>')
    patches = sorted(sens["per_patch"], key=int)
    colors = {"average_precision": "#2563eb", "best_f0_5": "#0f766e"}
    labels = {"average_precision": "AP", "best_f0_5": "Best F0.5"}
    y_zero, y_max = 360.0, 1.05
    plot_x, plot_w = 86.0, 700.0

    def y_of(value: float) -> float:
        return y_zero - (float(value) / y_max) * 260.0

    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        y = y_of(tick)
        parts.append(f'<line x1="{plot_x:.1f}" y1="{y:.1f}" x2="{plot_x + plot_w:.1f}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{plot_x - 10:.1f}" y="{y + 4:.1f}" text-anchor="end" class="small">{tick:.1f}</text>')
    parts.append(f'<line x1="{plot_x:.1f}" y1="{y_zero:.1f}" x2="{plot_x + plot_w:.1f}" y2="{y_zero:.1f}" class="axis"/>')
    group_w = plot_w / len(patches)
    bar_w = 74.0
    for gi, patch in enumerate(patches):
        block = sens["per_patch"][patch]
        group_cx = plot_x + group_w * (gi + 0.5)
        for mi, metric_key in enumerate(("average_precision", "best_f0_5")):
            metric = block[metric_key]
            value = float(metric["mean"])
            std = float(metric["std_sample"])
            cx = group_cx + (mi - 0.5) * (bar_w + 18.0)
            top = y_of(value)
            parts.append(f'<rect x="{cx - bar_w / 2:.1f}" y="{top:.1f}" width="{bar_w:.1f}" height="{y_zero - top:.1f}" rx="4" fill="{colors[metric_key]}" opacity="0.88"/>')
            ylo, yhi = y_of(max(0.0, value - std)), y_of(min(y_max, value + std))
            parts.append(f'<line x1="{cx:.1f}" y1="{ylo:.1f}" x2="{cx:.1f}" y2="{yhi:.1f}" stroke="#111827" stroke-width="1.5"/>')
            for yy in (ylo, yhi):
                parts.append(f'<line x1="{cx - 8:.1f}" y1="{yy:.1f}" x2="{cx + 8:.1f}" y2="{yy:.1f}" stroke="#111827" stroke-width="1.5"/>')
            parts.append(f'<text x="{cx:.1f}" y="{top - 9:.1f}" text-anchor="middle" class="val">{value:.3f}</text>')
            parts.append(f'<text x="{cx:.1f}" y="{y_zero + 20:.1f}" text-anchor="middle" class="small">{esc(labels[metric_key])} ± {std:.3f}</text>')
        parts.append(f'<text x="{group_cx:.1f}" y="{y_zero + 42:.1f}" text-anchor="middle" class="label" font-weight="700">patch {patch} vox</text>')
        parts.append(f'<text x="{group_cx:.1f}" y="{y_zero + 58:.1f}" text-anchor="middle" class="small">{block["tiles_evaluated"]} tiles · {block["points_scored"]:,} points</text>')
    parts.append('<rect x="32" y="428" width="776" height="28" rx="4" fill="#fef2f2" stroke="#fecaca"/>')
    parts.append('<text x="42" y="446" class="caveat">SECONDARY ONLY — top-ink tiles have very high ink prevalence; NOT comparable to the primary 1,891-tile result and NOT holdout.</text>')
    parts.append('<text x="32" y="466" class="small">Bars: mean across 3 seeds; whiskers: ±1 sample std. Selection rule: top_ink_on_256_tile_grid_v1. Source: results/r4_0_sensitivity_summary.json.</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def make_qualitative_svg(example: dict[str, Any]) -> str:
    w, h = 980, 600
    counts = example["tile_counts"]
    inference = example["inference"]
    parts = svg_header(w, h, "R4.0 qualitative example on one real PHerc1667 validation tile")
    parts.append('<text x="32" y="38" class="title">Qualitative example — one real PHerc1667 validation tile (illustrative only)</text>')
    parts.append(
        f'<text x="32" y="60" class="sub">Deterministic mixed-label tile (≥30 points/class, total closest to median): '
        f'{int(counts["points_scored"])} points ({int(counts["positive_points"])} ink / {int(counts["negative_points"])} background) '
        f'· seed {int(example["seed"])} teacher · patch {int(inference["patch_side_vox"])} vox = {float(inference["patch_side_mm"]):.3f} mm</text>'
    )

    hist = example["probability_histogram"]
    pos_counts = [int(v) for v in hist["positive_counts"]]
    neg_counts = [int(v) for v in hist["negative_counts"]]
    n_pos = int(counts["positive_points"])
    n_neg = int(counts["negative_points"])
    pos_pct = [100.0 * v / n_pos for v in pos_counts]
    neg_pct = [100.0 * v / n_neg for v in neg_counts]

    # Left panel: predicted-probability histogram by true class (aggregated bins only).
    px, py, pw, ph = 78.0, 145.0, 395.0, 240.0
    y_max = 80.0
    def y_hist(v: float) -> float:
        return py + ph - (float(v) / y_max) * ph
    parts.append('<text x="42" y="104" class="label" font-weight="700">Predicted ink probability by true class</text>')
    parts.append('<text x="42" y="121" class="small">Share of labeled points in the tile (%); 10 bins of width 0.1</text>')
    for tick in (0, 20, 40, 60, 80):
        yy = y_hist(tick)
        parts.append(f'<line x1="{px:.1f}" y1="{yy:.1f}" x2="{px + pw:.1f}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{px - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" class="small">{tick}</text>')
    parts.append(f'<line x1="{px:.1f}" y1="{py + ph:.1f}" x2="{px + pw:.1f}" y2="{py + ph:.1f}" class="axis"/>')
    group_w = pw / 10.0
    bar_w = 12.5
    for i in range(10):
        cx = px + group_w * (i + 0.5)
        for off, val, color in ((-bar_w / 2 - 1.0, pos_pct[i], "#2563eb"), (bar_w / 2 + 1.0, neg_pct[i], "#f97316")):
            top = y_hist(val)
            parts.append(f'<rect x="{cx + off - bar_w / 2:.1f}" y="{top:.1f}" width="{bar_w:.1f}" height="{py + ph - top:.1f}" rx="2" fill="{color}" opacity="0.9"/>')
        if i % 2 == 0:
            parts.append(f'<text x="{cx:.1f}" y="{py + ph + 18:.1f}" text-anchor="middle" class="small">{(i + 0.5) / 10:.2f}</text>')
    parts.append(f'<text x="{px + pw / 2:.1f}" y="{py + ph + 38:.1f}" text-anchor="middle" class="small">bin center (0.0 → 1.0)</text>')
    parts.append(f'<rect x="{px + 172:.1f}" y="{py + 8:.1f}" width="10" height="10" fill="#2563eb"/><text x="{px + 187:.1f}" y="{py + 17:.1f}" class="small">ink (n={n_pos})</text>')
    parts.append(f'<rect x="{px + 272:.1f}" y="{py + 8:.1f}" width="10" height="10" fill="#f97316"/><text x="{px + 287:.1f}" y="{py + 17:.1f}" class="small">background (n={n_neg})</text>')

    # Right panel: mean predicted probability by class.
    rx, ry, rw, rh = 595.0, 145.0, 310.0, 240.0
    summary = example["predicted_probability_summary"]
    def y_prob(v: float) -> float:
        return ry + rh - float(v) * rh
    parts.append('<text x="535" y="104" class="label" font-weight="700">Mean predicted probability</text>')
    parts.append('<text x="535" y="121" class="small">Class mean over the same labeled points (0 → 1)</text>')
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        yy = y_prob(tick)
        parts.append(f'<line x1="{rx:.1f}" y1="{yy:.1f}" x2="{rx + rw:.1f}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{rx - 8:.1f}" y="{yy + 4:.1f}" text-anchor="end" class="small">{tick:.2f}</text>')
    parts.append(f'<line x1="{rx:.1f}" y1="{ry + rh:.1f}" x2="{rx + rw:.1f}" y2="{ry + rh:.1f}" class="axis"/>')
    for i, (label, key, color) in enumerate((("ink", "positive_mean", "#2563eb"), ("background", "negative_mean", "#f97316"))):
        value = float(summary[key])
        cx = rx + rw * (0.3 + 0.4 * i)
        bw = 68.0
        top = y_prob(value)
        parts.append(f'<rect x="{cx - bw / 2:.1f}" y="{top:.1f}" width="{bw:.1f}" height="{ry + rh - top:.1f}" rx="4" fill="{color}" opacity="0.9"/>')
        parts.append(f'<text x="{cx:.1f}" y="{top - 9:.1f}" text-anchor="middle" class="val">{value:.3f}</text>')
        median_key = "positive_median" if i == 0 else "negative_median"
        median_value = float(summary[median_key])
        parts.append(f'<text x="{cx:.1f}" y="{ry + rh + 20:.1f}" text-anchor="middle" class="label">{esc(label)}</text>')
        parts.append(f'<text x="{cx:.1f}" y="{ry + rh + 36:.1f}" text-anchor="middle" class="small">median {median_value:.3f}</text>')

    metrics = example["metrics"]
    parts.append('<rect x="42" y="440" width="896" height="42" rx="5" fill="#eff6ff" stroke="#bfdbfe"/>')
    parts.append(f'<text x="54" y="458" class="label"><tspan font-weight="700">Single-tile metrics:</tspan> AP {float(metrics["average_precision"]):.4f} · F0.5@0.5 {float(metrics["f0_5_at_0_5"]):.4f} · best F0.5 {float(metrics["best_f0_5"]):.4f} at threshold {float(metrics["best_f0_5_threshold"]):.4f} · {int(counts["points_scored"])} labeled points</text>')
    parts.append('<rect x="42" y="490" width="896" height="42" rx="5" fill="#fef2f2" stroke="#fecaca"/>')
    parts.append('<text x="54" y="508" class="caveat">ILLUSTRATIVE ONLY — one deterministic tile, not outcome-selected; not a performance estimate, not holdout, not cross-scroll, not readable text.</text>')
    parts.append('<text x="54" y="524" class="small">Aggregate chart only: no CT pixels, labels, coordinates, per-point scores or prediction maps are published. Full evidence remains the 1,891-tile validation above.</text>')
    parts.append('<text x="32" y="556" class="small">Selection rule: mixed_label_tile_min_30_per_class_median_total_v1 (tile key/bbox not published). Source: results/r4_0_qualitative_example.json.</text>')
    parts.append('<text x="32" y="574" class="small">Reproduce on CPU with repro/qualitative_example.py using public PHerc1667 data and the frozen split/labels hashes; optional local-only panel is never redistributed.</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def make_ensemble_svg(ens: dict[str, Any]) -> str:
    w, h = 980, 570
    parts = svg_header(w, h, "R4.0 3-seed ensemble — internal PHerc1667 validation")
    parts.append('<text x="32" y="38" class="title">R4.0 3-seed ensemble — internal PHerc1667 validation</text>')
    parts.append('<text x="32" y="60" class="sub">1,891 tiles · 158,385 labeled points · patch 128 vox (0.307 mm) · bars: score, whiskers: 95% spatial block-bootstrap CI (1,000 draws, seed 13, 229 blocks)</text>')

    seeds = ["13", "27", "42"]
    colors = {"13": "#2563eb", "27": "#0f766e", "42": "#b45309", "ensemble": "#6d28d9"}
    labels = {"13": "seed 13", "27": "seed 27", "42": "seed 42", "ensemble": "ensemble"}
    panels = [
        ("average_precision", "Average precision (AP)", 32.0),
        ("f0_5_at_0_5", "F0.5@0.5 (fixed threshold)", 510.0),
    ]
    y_zero, y_max = 405.0, 0.70

    def y_of(value: float) -> float:
        return y_zero - (float(value) / y_max) * 275.0

    observed = ens["observed"]
    boot = ens["bootstrap"]
    prevalence = float(ens["validation"]["prevalence"])
    for metric_key, panel_title, x0 in panels:
        parts.append(f'<text x="{x0}" y="102" class="label" font-weight="700">{esc(panel_title)}</text>')
        plot_x, plot_w = x0 + 38.0, 360.0
        for tick in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            y = y_of(tick)
            parts.append(f'<line x1="{plot_x:.1f}" y1="{y:.1f}" x2="{plot_x + plot_w:.1f}" y2="{y:.1f}" class="grid"/>')
            parts.append(f'<text x="{plot_x - 6:.1f}" y="{y + 4:.1f}" text-anchor="end" class="small">{tick:.1f}</text>')
        parts.append(f'<line x1="{plot_x:.1f}" y1="{y_zero:.1f}" x2="{plot_x + plot_w:.1f}" y2="{y_zero:.1f}" class="axis"/>')
        if metric_key == "average_precision":
            yprev = y_of(prevalence)
            parts.append(f'<line x1="{plot_x:.1f}" y1="{yprev:.1f}" x2="{plot_x + plot_w:.1f}" y2="{yprev:.1f}" stroke="#6b7280" stroke-width="1.3" stroke-dasharray="5 4"/>')
            parts.append(f'<text x="{plot_x + 2:.1f}" y="{yprev - 5:.1f}" class="small">prevalence baseline {prevalence:.3f}</text>')
        group_w = plot_w / 4.0
        bar_w = 42.0
        for i, key in enumerate(seeds + ["ensemble"]):
            if key == "ensemble":
                value = float(observed["ensemble"][metric_key])
                ci = boot["ensemble"][metric_key]
            else:
                value = float(observed["per_seed"][key][metric_key])
                ci = boot["per_seed"][key][metric_key]
            lo, hi = float(ci["ci95_low"]), float(ci["ci95_high"])
            cx = plot_x + group_w * (i + 0.5)
            top = y_of(value)
            parts.append(f'<rect x="{cx - bar_w / 2:.1f}" y="{top:.1f}" width="{bar_w:.1f}" height="{y_zero - top:.1f}" rx="4" fill="{colors[key]}" opacity="0.90"/>')
            ylo, yhi = y_of(lo), y_of(hi)
            parts.append(f'<line x1="{cx:.1f}" y1="{ylo:.1f}" x2="{cx:.1f}" y2="{yhi:.1f}" stroke="#111827" stroke-width="1.4"/>')
            for yy in (ylo, yhi):
                parts.append(f'<line x1="{cx - 6:.1f}" y1="{yy:.1f}" x2="{cx + 6:.1f}" y2="{yy:.1f}" stroke="#111827" stroke-width="1.4"/>')
            parts.append(f'<text x="{cx:.1f}" y="{top - 8:.1f}" text-anchor="middle" class="val">{value:.3f}</text>')
            parts.append(f'<text x="{cx:.1f}" y="{y_zero + 18:.1f}" text-anchor="middle" class="small">{esc(labels[key])}</text>')
            parts.append(f'<text x="{cx:.1f}" y="{y_zero + 32:.1f}" text-anchor="middle" class="small">[{lo:.3f}, {hi:.3f}]</text>')

    parts.append('<line x1="32" y1="470" x2="948" y2="470" class="axis"/>')
    single = observed["single_seed_mean"]
    best_seed = max(seeds, key=lambda s: float(observed["per_seed"][s]["average_precision"]))
    best_ap = float(observed["per_seed"][best_seed]["average_precision"])
    parts.append(f'<text x="32" y="491" class="small">Ensemble AP {float(observed["ensemble"]["average_precision"]):.4f} vs single-seed mean {float(single["average_precision"]):.4f} ± {float(observed["single_seed_std_sample"]["average_precision"]):.4f}; best single seed AP {best_ap:.4f} (seed {best_seed}). Mean of 3 released maps; no TTA.</text>')
    parts.append('<rect x="32" y="504" width="916" height="26" rx="4" fill="#fef2f2" stroke="#fecaca"/>')
    parts.append('<text x="42" y="521" class="caveat">INTERNAL VALIDATION ONLY — ensemble does not beat the best single seed; not holdout, not cross-scroll, no external baseline, no readable text.</text>')
    parts.append('<text x="32" y="549" class="small">Source: results/r4_0_ensemble_validation.json. best_f0_5 threshold is selected in-sample; f0_5_at_0_5 uses fixed threshold 0.5. No per-point scores are published.</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main() -> int:
    summary = json.loads((RESULTS / "r4_0_3seed_summary.json").read_text(encoding="utf-8"))
    sens = json.loads((RESULTS / "r4_0_sensitivity_summary.json").read_text(encoding="utf-8"))
    qualitative = json.loads((RESULTS / "r4_0_qualitative_example.json").read_text(encoding="utf-8"))
    ensemble = json.loads((RESULTS / "r4_0_ensemble_validation.json").read_text(encoding="utf-8"))
    FIGURES.mkdir(parents=True, exist_ok=True)
    outputs = {
        "validation_summary.svg": make_validation_svg(summary),
        "patch_sensitivity.svg": make_sensitivity_svg(sens),
        "qualitative_example.svg": make_qualitative_svg(qualitative),
        "ensemble_summary.svg": make_ensemble_svg(ensemble),
    }
    for name, text in outputs.items():
        path = FIGURES / name
        path.write_text(text, encoding="utf-8", newline="\n")
        ET.parse(path)  # fail if not well-formed XML
    print(json.dumps({"status": "FIGURES_BUILT", "files": sorted(outputs)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
