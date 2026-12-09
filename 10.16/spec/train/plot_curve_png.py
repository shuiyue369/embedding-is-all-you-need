# -*- coding: utf-8 -*-
"""用 Pillow 画 std vs 矩阵版 的训练曲线 PNG（无 matplotlib 依赖）。"""
import json
import os

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = [json.loads(l) for l in open(os.path.join(ROOT, "results", "train_long.jsonl"),
                                    encoding="utf-8") if l.strip()]
std = [z for z in rows if z["tag"] == "std"]
mat = [z for z in rows if z["tag"] != "std"]

W, H = 1200, 470
img = Image.new("RGB", (W, H), "white")
dr = ImageDraw.Draw(img)
try:
    F = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 15)
    Fs = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 12)
    Fb = ImageFont.truetype("C:/Windows/Fonts/msyhl.ttc", 17)
except Exception:
    F = Fs = Fb = ImageFont.load_default()

C_STD, C_MAT = (43, 108, 176), (192, 86, 33)
maxx = max(z["tokens"] for z in std + mat) / 1e6


def panel(x0, y0, w, h, key, title, fmt):
    vals = [z[key] for z in std + mat]
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    lo -= rng * 0.10
    hi += rng * 0.10
    dr.rectangle([x0, y0, x0 + w, y0 + h], fill="white", outline=(200, 210, 220))
    dr.text((x0 + w / 2, y0 - 24), title, font=Fb, fill=(30, 40, 55), anchor="mm")
    for i in range(5):
        yy = y0 + h * i / 4
        dr.line([x0, yy, x0 + w, yy], fill=(238, 242, 247))
        dr.text((x0 - 8, yy), fmt(hi - (hi - lo) * i / 4), font=Fs,
                fill=(110, 125, 145), anchor="rm")
    for g, c in ((std, C_STD), (mat, C_MAT)):
        pts = [(x0 + w * z["tokens"] / 1e6 / maxx,
                y0 + h * (hi - z[key]) / (hi - lo)) for z in g]
        dr.line(pts, fill=c, width=2)
    dr.text((x0 + w / 2, y0 + h + 22), "训练 token 量 (M)", font=Fs,
            fill=(70, 85, 105), anchor="mm")
    for i in range(5):
        dr.text((x0 + w * i / 4, y0 + h + 6), f"{maxx*i/4:.0f}",
                font=Fs, fill=(110, 125, 145), anchor="ma")


dr.text((W / 2, 20), "std(普通transformer)  vs  矩阵版(跨行注意力+三维MLP)", font=Fb,
        fill=(20, 30, 45), anchor="mm")
dr.text((W / 2, 42), "vocab 2000 · d=256 · 3 block · 单头 · 逐行 RoPE · 60M token",
        font=Fs, fill=(100, 115, 135), anchor="mm")
panel(80, 80, 470, 290, "val_loss", "验证损失（越低越好）", lambda v: f"{v:.3f}")
panel(650, 80, 470, 290, "top5", "top-5 准确率（越高越好）", lambda v: f"{v*100:.1f}%")
dr.line([665, 415, 700, 415], fill=C_STD, width=3)
dr.text((708, 415), "std  (1.17M tok/min)", font=Fs, fill=(40, 55, 75), anchor="lm")
dr.line([905, 415, 940, 415], fill=C_MAT, width=3)
dr.text((948, 415), "矩阵版 r=4  (0.40M tok/min)", font=Fs, fill=(40, 55, 75), anchor="lm")

out = os.path.join(ROOT, "results", "curve_std_vs_mat.png")
img.save(out)
print("已写出", out, img.size)
