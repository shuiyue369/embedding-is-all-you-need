# -*- coding: utf-8 -*-
"""用 Pillow 画结果图（本环境没有 matplotlib）。

图 1  参数账：加行 vs 加宽 d —— 达到同样语义容量所需的参数量
图 2  语言模型：r 对 val_loss / ppl / 行有效秩
图 3  分类：r 对 test_acc（senti / lcqmc）
图 4  探针：r 对 token 保留 / 标签提取
"""
import json
import math
import os

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "plots")
os.makedirs(OUT, exist_ok=True)

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\arial.ttf",
]


def font(size):
    for p in FONT_CANDIDATES:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_jsonl(name):
    p = os.path.join(RES, name)
    out = []
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


class Plot:
    def __init__(self, w=900, h=560, title=""):
        self.im = Image.new("RGB", (w, h), "white")
        self.d = ImageDraw.Draw(self.im)
        self.w, self.h = w, h
        self.box = (100, 60, w - 40, h - 80)     # 绘图区
        if title:
            self.d.text((w // 2 - len(title) * 8, 16), title, fill="black",
                        font=font(22))

    def axes(self, xmin, xmax, ymin, ymax, xlabel, ylabel, logy=False):
        x0, y0, x1, y1 = self.box
        self.d.rectangle([x0, y0, x1, y1], outline=(120, 120, 120))
        self.xmin, self.xmax = xmin, xmax
        self.ymin, self.ymax = ymin, ymax
        self.logy = logy
        for i in range(6):
            gx = xmin + (xmax - xmin) * i / 5
            px = x0 + (x1 - x0) * i / 5
            self.d.line([px, y0, px, y1], fill=(235, 235, 235))
            self.d.text((px - 12, y1 + 8), f"{gx:g}", fill=(60, 60, 60), font=font(14))
        for i in range(6):
            if logy:
                gy = ymin * (ymax / ymin) ** (i / 5)
            else:
                gy = ymin + (ymax - ymin) * i / 5
            py = y1 - (y1 - y0) * i / 5
            self.d.line([x0, py, x1, py], fill=(235, 235, 235))
            self.d.text((8, py - 8), f"{gy:.3g}", fill=(60, 60, 60), font=font(14))
        self.d.text(((x0 + x1) // 2 - len(xlabel) * 4, self.h - 46), xlabel,
                    fill="black", font=font(17))
        self.d.text((x0, y0 - 26), ylabel, fill="black", font=font(17))

    def pt(self, x, y):
        x0, y0, x1, y1 = self.box
        fx = (x - self.xmin) / max(1e-12, self.xmax - self.xmin)
        if self.logy:
            fy = ((math.log(max(y, 1e-12)) - math.log(self.ymin)) /
                  max(1e-12, math.log(self.ymax) - math.log(self.ymin)))
        else:
            fy = (y - self.ymin) / max(1e-12, self.ymax - self.ymin)
        return x0 + fx * (x1 - x0), y1 - fy * (y1 - y0)

    def line(self, pts, color, width=3, dash=False):
        pp = [self.pt(x, y) for x, y in pts]
        for i in range(len(pp) - 1):
            self.d.line([pp[i], pp[i + 1]], fill=color, width=width)
        for p in pp:
            self.d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=color)

    def legend(self, items, pos=None):
        x, y = pos or (self.box[0] + 16, self.box[1] + 12)
        for name, color in items:
            self.d.line([x, y + 8, x + 26, y + 8], fill=color, width=3)
            self.d.text((x + 32, y), name, fill="black", font=font(15))
            y += 24

    def save(self, name):
        p = os.path.join(OUT, name)
        self.im.save(p)
        print("saved", p)


COL = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (148, 103, 189),
       (255, 127, 14), (23, 190, 207)]


def fig_budget():
    p = os.path.join(RES, "budget_accounting.json")
    if not os.path.exists(p):
        return
    b = json.load(open(p, encoding="utf-8"))
    rows = b["rows"]
    pl = Plot(920, 580, "语义容量 vs 参数量：加行 r 便宜，加宽 d 昂贵")
    pl.axes(0, 16, 1e6, 5e8, "语义容量 r×d ÷ 256（= r，因为 d 固定 256）",
            "达到该容量所需总参数（对数轴）", logy=True)
    pl.line([(z["r"], z["params"]) for z in rows], COL[0])
    pl.line([(z["r"], z["params_of_that_d"]) for z in rows], COL[1])
    pl.legend([("加行：r×256，d 固定 256（参数几乎不变）", COL[0]),
               ("加宽：单行 d=r×256（参数 ∝ d²）", COL[1])],
              pos=(pl.box[0] + 16, pl.box[1] + 70))
    pl.save("fig1_budget.png")


def fig_lm():
    recs = [z for z in load_jsonl("lm_sweep.jsonl") if z.get("steps", 0) > 300]
    if not recs:
        return
    groups = {}
    for z in recs:
        groups.setdefault(z["steps"], []).append(z)
    for gi, (steps, g) in enumerate(sorted(groups.items())):
        g.sort(key=lambda z: z["r"])
        pl = Plot(920, 560, f"语言模型：r 的影响（固定 token 预算 {g[0]['tokens_seen']/1e6:.0f}M，d=256）")
        lo = min(z["val_loss"] for z in g)
        hi = max(z["val_loss"] for z in g)
        pl.axes(0, max(4, g[-1]["r"] * 1.1), lo - 0.02, hi + 0.02,
                "r（行数）", "验证集交叉熵（越低越好）")
        pl.line([(z["r"], z["val_loss"]) for z in g], COL[0])
        pl.legend([("val_loss", COL[0])])
        pl.save(f"fig2_lm_val_{steps}.png")

        pl2 = Plot(920, 560, f"语言模型：行是否真的分化（token 预算 {g[0]['tokens_seen']/1e6:.0f}M）")
        pr = [(z["r"], z["row_eff_rank"]) for z in g
              if z.get("row_eff_rank") is not None]
        if pr:
            pl2.axes(0, max(4, g[-1]["r"] * 1.1), 0, max(z["r"] for z in g) * 1.05,
                     "r（行数）", "行有效秩（上限 = r）")
            pl2.line(pr, COL[2])
            pl2.line([(0, 0), (max(z["r"] for z in g), max(z["r"] for z in g))],
                     (170, 170, 170))
            pl2.legend([("实测行有效秩", COL[2]), ("上限 r", (170, 170, 170))])
            pl2.save(f"fig3_lm_rowrank_{steps}.png")


def fig_cls():
    recs = [z for z in load_jsonl("cls_sweep.jsonl") if z.get("steps", 0) > 100]
    if not recs:
        return
    for task in sorted(set(z["task"] for z in recs)):
        g = [z for z in recs if z["task"] == task]
        g.sort(key=lambda z: z["r"])
        pl = Plot(920, 560, f"{task}：r 对测试准确率的影响（d=256，参数量随 r 只涨 0.3%）")
        vals = [z["test_acc_last"] for z in g] + [z["test_acc_best"] for z in g]
        pl.axes(0, max(4, g[-1]["r"] * 1.1), min(vals) - 0.02, max(vals) + 0.02,
                "r（行数）", "测试准确率")
        pl.line([(z["r"], z["test_acc_last"]) for z in g], COL[0])
        pl.line([(z["r"], z["test_acc_best"]) for z in g], COL[1])
        pl.legend([("最后一轮", COL[0]), ("验证集最优轮", COL[1])])
        pl.save(f"fig4_cls_{task}.png")


def fig_probe():
    recs = load_jsonl("probe.jsonl")
    if not recs:
        return
    for task in sorted(set(z["task"] for z in recs)):
        g = [z for z in recs if z["task"] == task]
        g.sort(key=lambda z: z["r"])
        # 末层的 token 保留(mean) 与 标签提取(mean)
        pts_t, pts_l = [], []
        for z in g:
            L = z["layers"][-1]
            if L["token_probe"].get("mean") is not None:
                pts_t.append((z["r"], L["token_probe"]["mean"]))
            if L["label_probe"].get("mean") is not None:
                pts_l.append((z["r"], L["label_probe"]["mean"]))
        if not pts_t and not pts_l:
            continue
        ally = [y for _, y in pts_t + pts_l]
        pl = Plot(920, 560, f"{task}：末层探针 vs r（冻结模型 + 线性探针）")
        pl.axes(0, max(4, g[-1]["r"] * 1.1), 0, max(ally) * 1.15,
                "r（行数）", "线性探针准确率")
        if pts_t:
            pl.line(pts_t, COL[0])
        if pts_l:
            pl.line(pts_l, COL[1])
        pl.legend([("token 保留（预测原字）", COL[0]),
                   ("标签提取（预测整句标签）", COL[1])])
        pl.save(f"fig5_probe_{task}.png")


def fig_final():
    """最终实验：r vs 分类准确率 / 语言模型 val_loss（逐行 gain 开关两条线）"""
    cls = load_jsonl("cls_final.jsonl")
    if cls:
        for task in sorted(set(z["task"] for z in cls)):
            g = [z for z in cls if z["task"] == task and z.get("steps") == 600]
            if not g:
                continue
            vals = [z["test_acc_last"] for z in g]
            pl = Plot(920, 580, f"{task}：r 对测试准确率的影响（d=256，参数量差 <1%）")
            pl.axes(0, max(4, max(z['r'] for z in g) * 1.1),
                    min(vals) - 0.02, max(vals) + 0.02, "r（行数）", "测试准确率")
            for k, pg in enumerate((False, True)):
                gg = sorted([z for z in g if z["per_row_gain"] == pg],
                            key=lambda z: z["r"])
                if gg:
                    pl.line([(z["r"], z["test_acc_last"]) for z in gg], COL[k])
            pl.legend([("逐行 gain 关", COL[0]), ("逐行 gain 开", COL[1])],
                      pos=(pl.box[0] + 16, pl.box[1] + 12))
            pl.save(f"fig6_final_cls_{task}.png")
    lm = load_jsonl("lm_final.jsonl")
    if lm:
        g = [z for z in lm if z.get("steps") == 4882]
        if g:
            vals = [z["val_loss"] for z in g]
            pl = Plot(920, 580, "语言模型：r 对验证损失的影响（20M token，d=256）")
            pl.axes(0, max(4, max(z['r'] for z in g) * 1.1),
                    min(vals) - 0.02, max(vals) + 0.02, "r（行数）", "验证集交叉熵")
            for k, pg in enumerate((False, True)):
                gg = sorted([z for z in g if z["per_row_gain"] == pg],
                            key=lambda z: z["r"])
                if gg:
                    pl.line([(z["r"], z["val_loss"]) for z in gg], COL[k])
            pl.legend([("逐行 gain 关", COL[0]), ("逐行 gain 开", COL[1])],
                      pos=(pl.box[0] + 16, pl.box[1] + 12))
            pl.save("fig7_final_lm.png")


if __name__ == "__main__":
    fig_budget()
    fig_lm()
    fig_cls()
    fig_probe()
    fig_final()
