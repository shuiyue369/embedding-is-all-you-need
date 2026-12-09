"""Aggregate run metrics into REPORT-ready markdown tables and an SVG curve."""
from __future__ import annotations

import glob
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

ORDER = ["A0", "A4", "A1", "A2", "A3", "A5", "A6", "A6b", "A7", "tau8n"]
COLORS = {
    "A0": "#d62728", "A4": "#1f77b4", "A1": "#2ca02c", "A2": "#9467bd",
    "A3": "#8c564b", "A5": "#e377c2", "A6": "#7f7f7f", "A6b": "#bcbd22",
    "A7": "#17becf", "tau8n": "#ff7f0e",
}


def load_runs(root: str) -> Dict[str, List[Dict[str, Any]]]:
    runs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for path in sorted(glob.glob(os.path.join(root, "*", "metrics.json"))):
        with open(path, "r", encoding="utf-8") as f:
            m = json.load(f)
        runs[m["config_name"]].append(m)
    for name in runs:
        runs[name].sort(key=lambda m: m["config"]["seed"])
    return runs


def mean_std(vals: Sequence[Optional[float]]) -> str:
    xs = [float(v) for v in vals if v is not None]
    if not xs:
        return "N/A"
    if len(xs) == 1:
        return f"{xs[0]:.4f}"
    return f"{statistics.mean(xs):.4f} ± {statistics.stdev(xs):.4f}"


def mean(vals: Sequence[Optional[float]]) -> Optional[float]:
    xs = [float(v) for v in vals if v is not None]
    return statistics.mean(xs) if xs else None


def at_step(m: Dict[str, Any], step: int) -> Optional[Dict[str, Any]]:
    for r in m.get("records", []):
        if int(r["step"]) == int(step):
            return r
    return None


def main(root: str = "runs", out_md: str = "summary.md") -> None:
    runs = load_runs(root)
    names = [n for n in ORDER if n in runs] + sorted(n for n in runs if n not in ORDER)
    lines: List[str] = []
    lines.append("# Automatic summary")
    lines.append("")
    lines.append(f"Loaded {sum(len(v) for v in runs.values())} completed runs.")
    lines.append("")
    lines.append("## Main results")
    lines.append("")
    lines.append("| Config | Seeds | Val loss (mean ± std) | Params | Peak MB | Mean step ms |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name in names:
        rs = runs[name]
        vals = [r["final"]["val_loss"] for r in rs]
        params = rs[0]["total_params"]
        peak = mean([r["training"].get("peak_mem_mb") for r in rs])
        step = mean([r["training"].get("mean_step_s") for r in rs])
        lines.append(
            f"| {name} | {len(rs)} | {mean_std(vals)} | {params:,} | "
            f"{'N/A' if peak is None else f'{peak:.0f}'} | "
            f"{'N/A' if step is None else f'{step*1000:.1f}'} |"
        )

    lines.append("")
    lines.append("## Diagnostics at step 0 / 1000 / 2000")
    lines.append("")
    for metric in ("max_cos", "selectivity", "grad_PR", "rel_update"):
        lines.append(f"### {metric}")
        lines.append("")
        lines.append("| Config | step 0 | step 1000 | step 2000 |")
        lines.append("|---|---:|---:|---:|")
        for name in names:
            cells = []
            for step in (0, 1000, 2000):
                cells.append(mean_std([at_step(r, step).get(metric) for r in runs[name]
                                       if at_step(r, step) is not None]))
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.append("")

    lines.append("## D6 permutation and D7 gate ablation")
    lines.append("")
    lines.append("| Config | D6 delta (permuted-normal) | D7 delta (no-memory-normal) |")
    lines.append("|---|---:|---:|")
    for name in names:
        d6 = [r["final"]["D6"]["delta"] for r in runs[name]]
        d7 = [r["final"]["D7"]["delta"] for r in runs[name]]
        lines.append(f"| {name} | {mean_std(d6)} | {mean_std(d7)} |")
    lines.append("")

    lines.append("## Final tau values (A0, first seed)")
    lines.append("")
    a0 = runs.get("A0")
    if a0:
        rec = at_step(a0[0], 2000)
        if rec and rec.get("tau"):
            lines.append(", ".join(f"{v:.3f}" for v in rec["tau"]))
        else:
            lines.append("N/A")
    else:
        lines.append("N/A")
    lines.append("")

    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {out_md}")

    # SVG curves: mean across seeds, one panel for val loss and one for max_cos.
    steps = [0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000]
    curves: Dict[str, Dict[str, List[Optional[float]]]] = {}
    for name in names:
        curves[name] = {"val_loss": [], "max_cos": []}
        for step in steps:
            vals_v, vals_c = [], []
            for r in runs[name]:
                rec = at_step(r, step)
                if rec is not None:
                    vals_v.append(rec.get("val_loss"))
                    vals_c.append(rec.get("max_cos"))
            curves[name]["val_loss"].append(mean(vals_v))
            curves[name]["max_cos"].append(mean(vals_c))

    def panel(ykey: str, title: str, y0: float, y1: float, origin: int) -> List[str]:
        width, height = 920, 320
        left, right, top, bottom = 70, 20, 35, 45
        plot_w = width - left - right
        plot_h = height - top - bottom
        y_top = origin + top
        y_bottom = y_top + plot_h
        out: List[str] = []
        out.append(f'<text x="{left}" y="{origin+18}" font-size="16" font-weight="bold">{title}</text>')
        out.append(f'<line x1="{left}" y1="{y_bottom}" x2="{left+plot_w}" y2="{y_bottom}" stroke="#333"/>')
        out.append(f'<line x1="{left}" y1="{y_top}" x2="{left}" y2="{y_bottom}" stroke="#333"/>')
        for k in range(5):
            y = y_bottom - k * plot_h / 4
            val = y0 + k * (y1 - y0) / 4
            out.append(f'<line x1="{left}" y1="{y}" x2="{left+plot_w}" y2="{y}" stroke="#eee"/>')
            out.append(f'<text x="{left-8}" y="{y+4}" text-anchor="end" font-size="11">{val:.2f}</text>')
        for i, step in enumerate(steps):
            x = left + i * plot_w / (len(steps) - 1)
            out.append(f'<text x="{x}" y="{y_bottom+18}" text-anchor="middle" font-size="11">{step}</text>')
        if ykey == "max_cos":
            yb = y_bottom - (0.0625 - y0) / (y1 - y0) * plot_h
            if y_top <= yb <= y_bottom:
                out.append(f'<line x1="{left}" y1="{yb}" x2="{left+plot_w}" y2="{yb}" stroke="#999" stroke-dasharray="4,4"/>')
                out.append(f'<text x="{left+plot_w-4}" y="{yb-4}" text-anchor="end" font-size="10" fill="#666">random per-cos 0.0625</text>')
        for name in names:
            pts = []
            for i, v in enumerate(curves[name][ykey]):
                if v is None:
                    continue
                x = left + i * plot_w / (len(steps) - 1)
                y = y_bottom - (v - y0) / (y1 - y0) * plot_h
                pts.append(f"{x:.1f},{y:.1f}")
            if pts:
                out.append(
                    f'<polyline fill="none" stroke="{COLORS.get(name, "#000")}" '
                    f'stroke-width="2" points="{" ".join(pts)}"/>'
                )
        return out

    # Determine ranges.
    all_v = [v for name in names for v in curves[name]["val_loss"] if v is not None]
    all_c = [v for name in names for v in curves[name]["max_cos"] if v is not None]
    v0, v1 = (min(all_v), max(all_v)) if all_v else (0, 1)
    c0, c1 = (min(all_c), max(all_c)) if all_c else (0, 1)
    v1 = max(v1, v0 + 0.1)
    c1 = max(c1, c0 + 0.1)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="920" height="760" '
           'font-family="monospace">']
    svg.append('<rect width="100%" height="100%" fill="white"/>')
    svg.append('<text x="70" y="28" font-size="20" font-weight="bold">'
               'TinyShakespeare: validation loss and retrieval strength</text>')
    svg.extend(panel("val_loss", "val loss (lower is better)", v0, v1, 55))
    svg.extend(panel("max_cos", "max cosine before tau (mean over seeds)", c0, c1, 390))
    # legend
    lx, ly = 70, 735
    for i, name in enumerate(names):
        col = i % 5
        row = i // 5
        x = lx + col * 170
        y = ly + row * 20
        svg.append(f'<line x1="{x}" y1="{y}" x2="{x+22}" y2="{y}" stroke="{COLORS.get(name, "#000")}" stroke-width="3"/>')
        svg.append(f'<text x="{x+28}" y="{y+4}" font-size="12">{name}</text>')
    svg.append("</svg>")
    with open("diagnostics.svg", "w", encoding="utf-8") as f:
        f.write("\n".join(svg))
    print("wrote diagnostics.svg")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "runs")
