# -*- coding: utf-8 -*-
"""Draw relationship curves for the five test tables (PNG, white background)."""
import os
import math
from PIL import Image, ImageDraw, ImageFont

W, H = 1600, 1000
L, R, T, B = 235, 275, 110, 200
PL, PR, PT, PB = L, W - R, T, H - B

C1 = [100, 150, 170, 190, 200, 210, 230, 250, 350]
IC0_1 = [2.88, 2.784, 2.254, 1.898, 1.818, 1.809, 1.966, 2.172, 4.715]
IC1_1 = [13.2, 8.266, 6.301, 5.640, 7.359, 9.348, 8.744, 11.015, 21.835]

R1 = [0.2, 0.5, 1, 2, 3, 5, 10, 30, 50]
UC2 = [0.01322, 4.19, 5.286, 6.777, 7.452, 7.958, 8.361, 8.512, 8.484]

V1 = [0.2, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.4]
IC0_3 = [1.776e-4, -1.065e-4, 1.892e-3, 9.1415e-2, 4.088, 206.532, 366.017, 448.152]
IC1_3 = [7.694e-8, 1.457e-7, 5.653e-6, 2.6117e-4, 0.012122, 5.705, 4.574, 8.677]

V3 = [3, 6, 8, 10, 12, 14, 16, 20]
UC4 = [2.177, 4.178, 5.477, 6.988, 8.251, 9.804, 11.124, 13.944]

V2 = [0, 0.1, 0.2, 0.3, 0.4]
UC5 = [8.871, 8.251, 6.159, 0.128941, 0.002699]


def load_font(size):
    for name in ("msyh.ttc", "simhei.ttf", "simsun.ttc"):
        p = os.path.join(r"C:\Windows\Fonts", name)
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


F_TICK = load_font(36)
F_LAB = load_font(44)
F_LEG = load_font(34)


def nice_step(span, target=5):
    if span <= 0:
        return 1.0
    raw = span / target
    mag = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * mag:
            return m * mag
    return 10 * mag


def fmt(v, step):
    if abs(v) < 1e-12:
        return "0"
    if step >= 1:
        return "%.0f" % v if abs(step - round(step)) < 1e-9 else "%.1f" % v
    dec = max(0, int(round(-math.log10(step))))
    return ("%." + str(dec) + "f") % v


def ticks(vmin, vmax, target=5):
    step = nice_step(vmax - vmin, target)
    start = math.floor(vmin / step + 1e-9) * step
    out = []
    v = start
    while v <= vmax + step * 1e-6:
        if v >= vmin - step * 1e-6:
            out.append(v)
        v += step
    return out, step


def draw_chart(path, xs, series, xlabel, ylab1, ylab2=None):
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([PL, PT, PR, PB], outline="black", width=2)

    xmin, xmax = min(xs), max(xs)
    if xmax == xmin:
        xmax = xmin + 1

    def series_max(axis):
        vals = [v for s in series if s["axis"] == axis for v in s["y"]]
        return max(max(vals), 0.0)

    y1max = series_max(1)
    y2max = series_max(2) if ylab2 else None

    y1step = nice_step(y1max if y1max > 0 else 1, 5)
    y1top = math.ceil(y1max / y1step - 1e-9) * y1step if y1max > 0 else y1step

    y2step = y2top = None
    if ylab2:
        y2step = nice_step(y2max if y2max > 0 else 1, 5)
        y2top = math.ceil(y2max / y2step - 1e-9) * y2step if y2max > 0 else y2step

    # horizontal grid + left labels
    n1 = int(round(y1top / y1step))
    for i in range(n1 + 1):
        val = i * y1step
        yy = PB - (PB - PT) * val / y1top
        d.line([PL, yy, PR, yy], fill=(215, 215, 215), width=1)
        if i > 0:
            t = fmt(val, y1step)
            tw = d.textlength(t, font=F_TICK)
            d.text((PL - 14 - tw, yy - 14), t, font=F_TICK, fill="black")

    # vertical grid + x labels
    xts, xstep = ticks(xmin, xmax, 6)
    for v in xts:
        xx = PL + (PR - PL) * (v - xmin) / (xmax - xmin)
        d.line([xx, PT, xx, PB], fill=(215, 215, 215), width=1)
        t = fmt(v, xstep)
        tw = d.textlength(t, font=F_TICK)
        d.text((xx - tw / 2, PB + 12), t, font=F_TICK, fill="black")

    # axis titles
    tw = d.textlength(xlabel, font=F_LAB)
    d.text(((PL + PR) / 2 - tw / 2, PB + 62), xlabel, font=F_LAB, fill="black")

    for label, xpos, ang in ((ylab1, 18, 90), (ylab2, W - 70, 270)) if ylab2 else ((ylab1, 18, 90),):
        tmp = Image.new("RGB", (420, 62), "white")
        td = ImageDraw.Draw(tmp)
        td.text((0, 0), label, font=F_LAB, fill="black")
        tmp = tmp.rotate(ang, expand=True)
        img.paste(tmp, (xpos, int((PT + PB) / 2 - tmp.height / 2)))

    if ylab2:
        n2 = int(round(y2top / y2step))
        for i in range(n2 + 1):
            if i == 0:
                continue
            val = i * y2step
            yy = PB - (PB - PT) * val / y2top
            t = fmt(val, y2step)
            d.text((PR + 14, yy - 14), t, font=F_TICK, fill="black")

    def px(x):
        return PL + (PR - PL) * (x - xmin) / (xmax - xmin)

    def py(y, axis):
        top = y1top if axis == 1 else y2top
        return PB - (PB - PT) * (y / top)

    for s in series:
        pts = [(px(x), py(y, s["axis"])) for x, y in zip(xs, s["y"])]
        d.line(pts, fill=s["color"], width=4, joint="curve")
        for (cx, cy) in pts:
            d.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=s["color"], outline="white", width=2)

    # legend
    widths = [d.textlength(s["name"], font=F_LEG) + 80 for s in series]
    total = sum(widths)
    lx = (PL + PR) / 2 - total / 2
    ly = PT + 20
    for s, wdt in zip(series, widths):
        d.line([lx, ly + 15, lx + 42, ly + 15], fill=s["color"], width=4)
        d.ellipse([lx + 15, ly + 9, lx + 27, ly + 21], fill=s["color"])
        d.text((lx + 52, ly), s["name"], font=F_LEG, fill="black")
        lx += wdt

    img.save(path, dpi=(350, 350))
    print("saved", path)


os.makedirs("charts", exist_ok=True)

draw_chart("charts/fig2.png", C1,
           [{"y": IC0_1, "name": "Ic0", "color": (192, 0, 0), "axis": 1},
            {"y": IC1_1, "name": "Ic1", "color": (31, 78, 121), "axis": 2}],
           "回路电容 C1 / pF", "Ic0 / mA", "Ic1 / mA")

draw_chart("charts/fig3.png", R1,
           [{"y": UC2, "name": "Uc", "color": (192, 0, 0), "axis": 1}],
           "负载电阻 R1 / kΩ", "Uc / V")

draw_chart("charts/fig4.png", V1,
           [{"y": IC0_3, "name": "Ic0", "color": (192, 0, 0), "axis": 1},
            {"y": IC1_3, "name": "Ic1", "color": (31, 78, 121), "axis": 2}],
           "激励幅度 V1 / V", "Ic0 / μA", "Ic1 / mA")

draw_chart("charts/fig5.png", V3,
           [{"y": UC4, "name": "Uc", "color": (192, 0, 0), "axis": 1}],
           "电源电压 V3 / V", "Uc / V")

draw_chart("charts/fig6.png", V2,
           [{"y": UC5, "name": "Uc", "color": (192, 0, 0), "axis": 1}],
           "基极偏置 V2 / V", "Uc / V")
