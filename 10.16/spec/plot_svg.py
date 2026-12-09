# -*- coding: utf-8 -*-
"""用纯 Python 生成 val 曲线 SVG（不依赖 matplotlib）。

用法: python plot_svg.py [输出路径]
"""
import json
import os
import sys

RES = os.path.join("10.16", "spec", "results")
RES_SUB = os.path.join(RES, "server")

RUNS = [
    ("r1_long", "r=1 d=256 b=5 (旧)", "#1f77b4"),
    ("r2_long", "r=2 d=256 b=5 (旧)", "#d62728"),
    ("long_c2_r1_d512_b2", "c2 r=1 d=512 b=2", "#2ca02c"),
    ("long_c3_r2_d512_b2", "c3 r=2 d=512 b=2", "#ff7f0e"),
    ("long_c1_r4_d256_b5", "c1 r=4 d=256 b=5", "#9467bd"),
]

W, H = 1000, 620
PAD_L, PAD_R, PAD_T, PAD_B = 78, 210, 40, 62


def load(name):
    for d in (RES, RES_SUB):
        p = os.path.join(d, name + ".jsonl")
        if os.path.exists(p):
            rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
            rows = [z for z in rows if "val_loss" in z and "tokens" in z]
            if rows:
                rows.sort(key=lambda z: z["tokens"])
                return rows
    return None


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        RES, "curves_val.svg")
    series = []
    for name, label, color in RUNS:
        rows = load(name)
        if rows:
            series.append((label, color, [(z["tokens"] / 1e9, z["val_loss"])
                                          for z in rows]))
    if not series:
        print("没有数据")
        return

    xs = [t for _, _, pts in series for t, _ in pts]
    ys = [v for _, _, pts in series for _, v in pts]
    xmin, xmax = 0.0, max(xs) * 1.02
    ymin, ymax = min(ys) * 0.985, max(ys) * 1.005
    pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B

    def X(t):
        return PAD_L + (t - xmin) / (xmax - xmin) * pw

    def Y(v):
        return PAD_T + (ymax - v) / (ymax - ymin) * ph

    s = ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
         'viewBox="0 0 %d %d" font-family="Segoe UI, Arial, sans-serif">'
         % (W, H, W, H)]
    s.append('<rect width="%d" height="%d" fill="#ffffff"/>' % (W, H))
    s.append('<text x="%d" y="24" font-size="16" font-weight="600" fill="#222">'
             'val loss vs 训练 token（各自 cosine 调度长度不同，跨曲线不严格可比）</text>'
             % PAD_L)

    # y 网格
    for i in range(6):
        v = ymin + (ymax - ymin) * i / 5
        y = Y(v)
        s.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e8e8e8"/>'
                 % (PAD_L, y, PAD_L + pw, y))
        s.append('<text x="%d" y="%.1f" font-size="11" fill="#666" '
                 'text-anchor="end">%.3f</text>' % (PAD_L - 8, y + 4, v))
    # x 网格
    for i in range(7):
        t = xmin + (xmax - xmin) * i / 6
        x = X(t)
        s.append('<line x1="%.1f" y1="%d" x2="%.1f" y2="%d" stroke="#e8e8e8"/>'
                 % (x, PAD_T, x, PAD_T + ph))
        s.append('<text x="%.1f" y="%d" font-size="11" fill="#666" '
                 'text-anchor="middle">%.1f</text>' % (x, PAD_T + ph + 18, t))
    s.append('<text x="%d" y="%d" font-size="12" fill="#444" '
             'text-anchor="middle">训练 token（十亿）</text>'
             % (PAD_L + pw // 2, H - 16))
    s.append('<text x="18" y="%d" font-size="12" fill="#444" '
             'transform="rotate(-90 18 %d)" text-anchor="middle">val loss</text>'
             % (PAD_T + ph // 2, PAD_T + ph // 2))

    # 曲线
    for label, color, pts in series:
        d = " ".join(("%.1f,%.1f" % (X(t), Y(v))) for t, v in pts)
        s.append('<polyline fill="none" stroke="%s" stroke-width="2" '
                 'points="%s"/>' % (color, d))
        b = min(pts, key=lambda z: z[1])
        s.append('<circle cx="%.1f" cy="%.1f" r="3.5" fill="%s"/>'
                 % (X(b[0]), Y(b[1]), color))

    # 图例
    ly = PAD_T + 6
    for label, color, pts in series:
        b = min(pts, key=lambda z: z[1])
        s.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="%s" '
                 'stroke-width="3"/>' % (PAD_L + pw + 18, ly, PAD_L + pw + 44,
                                         ly, color))
        s.append('<text x="%d" y="%d" font-size="11" fill="#222">%s</text>'
                 % (PAD_L + pw + 50, ly + 4, label))
        s.append('<text x="%d" y="%d" font-size="10" fill="#777">'
                 'best %.4f</text>' % (PAD_L + pw + 50, ly + 17, b[1]))
        ly += 40

    s.append("</svg>")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    open(out, "w", encoding="utf-8").write("\n".join(s))
    print("已写出", out)
    for label, color, pts in series:
        b = min(pts, key=lambda z: z[1])
        print("  %-22s %3d 点  最优 val %.4f @ %.2fB" % (label, len(pts), b[1], b[0]))


if __name__ == "__main__":
    main()
