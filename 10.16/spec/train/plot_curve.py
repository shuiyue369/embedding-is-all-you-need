# -*- coding: utf-8 -*-
"""画 std vs 矩阵版 的训练曲线（val_loss / top5 对 token 量），存成 SVG。"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", "train_long.jsonl"),
                                    encoding="utf-8") if l.strip()]
std = [z for z in rows if z["tag"] == "std"]
mat = [z for z in rows if z["tag"] != "std"]

W, H, PAD = 860, 340, 62
COLS = {"std": "#2b6cb0", "mat": "#c05621"}


def panel(x0, y0, w, h, key, title, fmt, invert=False):
    allv = [z[key] for z in std + mat]
    lo, hi = min(allv), max(allv)
    rng = (hi - lo) or 1.0
    lo -= rng * 0.08
    hi += rng * 0.08
    maxx = max(z["tokens"] for z in std + mat)
    out = [f'<text x="{x0+w/2:.0f}" y="{y0-12}" text-anchor="middle" '
           f'font-size="14" font-weight="600">{title}</text>']
    # 轴
    out.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="#fff" '
               f'stroke="#cbd5e0"/>')
    for i in range(5):
        yy = y0 + h * i / 4
        val = hi - (hi - lo) * i / 4
        out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+w}" y2="{yy:.1f}" '
                   f'stroke="#eef2f7"/>')
        out.append(f'<text x="{x0-6}" y="{yy+4:.1f}" text-anchor="end" '
                   f'font-size="10" fill="#718096">{fmt(val)}</text>')
    for name, g in (("std", std), ("mat_r4_3d", mat)):
        pts = []
        for z in g:
            px = x0 + w * z["tokens"] / maxx
            py = y0 + h * (hi - z[key]) / (hi - lo)
            pts.append(f"{px:.1f},{py:.1f}")
        out.append(f'<polyline points="{" ".join(pts)}" fill="none" '
                   f'stroke="{COLS["std"] if name=="std" else COLS["mat"]}" '
                   f'stroke-width="2"/>')
    for i in range(5):
        px = x0 + w * i / 4
        out.append(f'<text x="{px:.0f}" y="{y0+h+16}" text-anchor="middle" '
                   f'font-size="10" fill="#718096">{maxx*i/4/1e6:.0f}M</text>')
    out.append(f'<text x="{x0+w/2:.0f}" y="{y0+h+32}" text-anchor="middle" '
               f'font-size="11" fill="#4a5568">训练 token 量</text>')
    return "\n".join(out)


svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}">',
       f'<rect width="{W}" height="{H}" fill="#f7fafc"/>']
svg.append(f'<text x="{W/2:.0f}" y="26" text-anchor="middle" font-size="16" '
           f'font-weight="700">std(普通transformer) vs 矩阵版(跨行注意力+三维MLP)'
           f'  vocab2000 d256 3block 单头</text>')
svg.append(panel(PAD, 70, 350, 200, "val_loss", "验证损失 (越低越好)",
                 lambda v: f"{v:.3f}"))
svg.append(panel(PAD + 400, 70, 350, 200, "top5", "top-5 准确率 (越高越好)",
                 lambda v: f"{v*100:.1f}%"))
lx = PAD + 400
svg.append(f'<line x1="{lx}" y1="300" x2="{lx+26}" y2="300" '
           f'stroke="{COLS["std"]}" stroke-width="3"/>')
svg.append(f'<text x="{lx+32}" y="304" font-size="12">std (1.17M tok/min)</text>')
svg.append(f'<line x1="{lx+200}" y1="300" x2="{lx+226}" y2="300" '
           f'stroke="{COLS["mat"]}" stroke-width="3"/>')
svg.append(f'<text x="{lx+232}" y="304" font-size="12">矩阵版 r=4 (0.40M tok/min)</text>')
svg.append("</svg>")
out = os.path.join(ROOT, "results", "curve_std_vs_mat.svg")
open(out, "w", encoding="utf-8").write("\n".join(svg))
print("已写出", out)
print()
print("最终值：")
for name, g in (("std", std), ("mat_r4_3d", mat)):
    z = g[-1]
    print(f"  {name:<10} val={z['val_loss']:.4f} ppl={z['ppl']:.2f} "
          f"top1={z['top1']*100:.2f}% top5={z['top5']*100:.2f}% "
          f"params={z['params']:,} {z['secs']/60:.1f}min")
print()
print("按 token 对齐的 val 差值（mat - std，负=矩阵版更好）：")
sd = {z["step"]: z for z in std}
for z in mat:
    if z["step"] in sd:
        d = z["val_loss"] - sd[z["step"]]["val_loss"]
        print(f"  {z['tokens']/1e6:6.1f}M token: {d:+.4f}"
              f"{'   <- 矩阵版更好' if d < 0 else ''}")
