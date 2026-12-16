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


def main() -> int:
    summary = json.loads((RESULTS / "r4_0_3seed_summary.json").read_text(encoding="utf-8"))
    sens = json.loads((RESULTS / "r4_0_sensitivity_summary.json").read_text(encoding="utf-8"))
    FIGURES.mkdir(parents=True, exist_ok=True)
    outputs = {
        "validation_summary.svg": make_validation_svg(summary),
        "patch_sensitivity.svg": make_sensitivity_svg(sens),
    }
    for name, text in outputs.items():
        path = FIGURES / name
        path.write_text(text, encoding="utf-8", newline="\n")
        ET.parse(path)  # fail if not well-formed XML
    print(json.dumps({"status": "FIGURES_BUILT", "files": sorted(outputs)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
