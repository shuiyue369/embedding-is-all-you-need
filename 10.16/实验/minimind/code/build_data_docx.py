# -*- coding: utf-8 -*-
"""生成「数据册」版 Word 文档：只含原始记录与由原始记录直接计算的统计量。

原则：
  · 不含任何结论、判断、评价性措辞
  · 每个数值都能追溯到 jsonl / json 文件；派生量写明公式
  · 附录列出全部原始评估点

数据来源（全部在本地 results/ 下）：
  r1_round2.jsonl   r=1 第 2 轮 345 个评估点
  r4_round2.jsonl   r=4 第 2 轮 345 个评估点（含 weights 字段）
  three_ways.jsonl  三模型 × 四口径
  wa_r4_final.json  r=4 最终权重与逐层秩
  wa_r1_final.json  r=1 最终（对照）
  fig_final_*.png   曲线

用法: python build_data_docx.py
"""
import json
import math
import os
import statistics as st
from datetime import datetime

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "小模型对照_数据册_r4完成版.docx")
OLD = os.path.join(RES, "小模型对照_多行语义状态_最终报告.docx")

OFF1, OFF4, TOK = 10134, 9884, 87040
CJK = "微软雅黑"


# ------------------------------------------------------------------ 数据
def load_jsonl(name):
    rows = []
    for line in open(os.path.join(RES, name), encoding="utf-8-sig"):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return sorted(rows, key=lambda z: z["step"])


def load_json(name):
    with open(os.path.join(RES, name), encoding="utf-8") as f:
        return json.load(f)


def mm(z, off):
    return (z["step"] - off) * TOK / 1e6


def ols(xs, ys):
    """最小二乘：返回 (斜率, 斜率标准误, 截距, n)。"""
    n = len(xs)
    mx, my = st.mean(xs), st.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sl = sxy / sxx
    b = my - sl * mx
    resid = [y - (b + sl * x) for x, y in zip(xs, ys)]
    s2 = sum(r * r for r in resid) / (n - 2)
    se = math.sqrt(s2 / sxx)
    return sl, se, b, n


# ------------------------------------------------------------------ docx 工具
def set_cjk(run, size=None, bold=None, color=None):
    run.font.name = CJK
    run._element.rPr.rFonts.set(qn("w:eastAsia"), CJK)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def para(doc, text, size=10, bold=False, align=None, space_after=4, color=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_cjk(r, size, bold, color)
    p.paragraph_format.space_after = Pt(space_after)
    if align:
        p.alignment = align
    return p


def heading(doc, text, level=1):
    h = doc.add_heading(level=level)
    r = h.add_run(text)
    set_cjk(r, {1: 14, 2: 12, 3: 11}[level], True, (0x1F, 0x3A, 0x5F))
    return h


def table(doc, header, rows, widths=None, font=9, align_first_left=True,
          repeat_header=True):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(header):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        r = p.add_run(str(h))
        set_cjk(r, font, True, (0xFF, 0xFF, 0xFF))
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        shd = hdr[i]._tc.get_or_add_tcPr().makeelement(
            qn("w:shd"), {qn("w:val"): "clear", qn("w:color"): "auto",
                          qn("w:fill"): "25405F"})
        hdr[i]._tc.get_or_add_tcPr().append(shd)
    if repeat_header:
        tr = t.rows[0]._tr
        trPr = tr.get_or_add_trPr()
        th = trPr.makeelement(qn("w:tblHeader"), {qn("w:val"): "true"})
        trPr.append(th)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            r = p.add_run(str(v))
            set_cjk(r, font)
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT
                           if (i == 0 and align_first_left)
                           else WD_ALIGN_PARAGRAPH.CENTER)
            p.paragraph_format.space_after = Pt(0)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Cm(w)
    return t


def fig(doc, name, caption, width=16.0):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        para(doc, "（缺图 {}）".format(name), 9)
        return
    doc.add_picture(p, width=Cm(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(doc, caption, 8.5, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8,
         color=(0x55, 0x55, 0x55))


def landscape_section(doc):
    s = doc.add_section()
    s.orientation = WD_ORIENT.LANDSCAPE
    w, h = s.page_width, s.page_height
    s.page_width, s.page_height = h, w
    s.left_margin = Cm(1.4)
    s.right_margin = Cm(1.4)
    s.top_margin = Cm(1.4)
    s.bottom_margin = Cm(1.4)
    return s


# ------------------------------------------------------------------ 主流程
def main():
    a1 = load_jsonl("r1_aligned.jsonl")
    a4 = load_jsonl("r4_aligned.jsonl")
    r1 = [z for z in load_jsonl("r1_round2.jsonl") if z["step"] >= OFF1]
    r4 = [z for z in load_jsonl("r4_round2.jsonl") if z["step"] >= OFF4]
    three = [json.loads(l) for l in
             open(os.path.join(RES, "three_ways.jsonl"), encoding="utf-8-sig") if l.strip()]
    wa4 = load_json("wa_r4_final.json")
    wa1 = load_json("wa_r1_final.json")
    f1, f4 = r1[-1], r4[-1]

    def pick(ck):
        for rec in three:
            if rec["ckpt"] == ck:
                return rec["results"]
        return {}

    off_ = pick("pretrain_512.pth")
    r1w = pick("r1_round2.pt")
    r4w = pick("r4_round2.pt")
    SETNAMES = ["混合留出(960)", "混合留出全量(2000)", "纯中文留出", "训练见过(200)"]

    # 配对（按相同新数据量，容差 ±4M）
    pairs = []
    for z in r4:
        t = mm(z, OFF4)
        a = min(r1, key=lambda q: abs(mm(q, OFF1) - t))
        if abs(mm(a, OFF1) - t) <= 4:
            pairs.append((t, a, z))
    warm = [p for p in pairs if p[0] >= 100]
    dp = [z["ppl"] - a["ppl"] for _, a, z in warm]
    d1 = [(z["top1"] - a["top1"]) * 100 for _, a, z in warm]
    d5 = [(z["top5"] - a["top5"]) * 100 for _, a, z in warm]

    # 冷启动段（<100M）的 4 个点
    cold = [(t, z["ppl"] - a["ppl"]) for t, a, z in pairs if t < 100]

    # 回归
    xs = [t for t, _, _ in warm]
    slp, sep, _, nreg = ols(xs, dp)
    sl1, se1, _, _ = ols(xs, d1)
    sl5, se5, _, _ = ols(xs, d5)

    # 权重演化（每 200M 取一个点，直接来自 jsonl 的 weights 字段）
    wrows = []
    for target in range(0, 1800, 200):
        z = min(r4, key=lambda q: abs(mm(q, OFF4) - target))
        w = z["weights"]
        wrows.append(["{:.0f}".format(mm(z, OFF4)),
                      "{:.4f}".format(w[0]), "{:.4f}".format(w[1]),
                      "{:.4f}".format(w[2]), "{:.4f}".format(w[3]),
                      "{:.4f}".format(math.sqrt(sum(x * x for x in w)))])
    wfin = r4[-1]["weights"]
    wrows.append(["最终 {:.0f}".format(mm(r4[-1], OFF4)),
                  "{:.4f}".format(wfin[0]), "{:.4f}".format(wfin[1]),
                  "{:.4f}".format(wfin[2]), "{:.4f}".format(wfin[3]),
                  "{:.4f}".format(math.sqrt(sum(x * x for x in wfin)))])

    # 算力
    d, L, H, G, hd, inter, V = 512, 340, 8, 2, 64, 1408, 6400

    def macs(r):
        mlp = 3 * d * inter * r
        proj = (d * d + d * G * hd * 2 + d * d) * r
        att = 2 * L * H * hd * r * r
        ro = r * d * V
        return mlp, proj, att, ro

    m1 = macs(1)
    m4 = macs(4)
    t1 = sum(m1)
    t4 = sum(m4)

    # ================================================================ 文档
    doc = Document()
    s0 = doc.sections[0]
    s0.top_margin = s0.bottom_margin = Cm(2.0)
    s0.left_margin = s0.right_margin = Cm(2.2)
    stn = doc.styles["Normal"]
    stn.font.name = CJK
    stn.font.size = Pt(10)
    stn.element.rPr.rFonts.set(qn("w:eastAsia"), CJK)

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("多行语义状态（r×d）对照实验 · 数据册")
    set_cjk(r, 19, True, (0x1F, 0x3A, 0x5F))
    t2 = doc.add_paragraph()
    t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t2.add_run("r = 4 完成版")
    set_cjk(r, 13, True, (0x1F, 0x3A, 0x5F))
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run("仅原始记录与由原始记录直接计算的统计量 · 无结论\n"
                    "整理时间 {}".format(datetime.now().strftime("%Y-%m-%d %H:%M")))
    set_cjk(r, 9, False, (0x66, 0x66, 0x66))
    doc.add_paragraph()

    # ---------------- 0 数据来源
    heading(doc, "0  数据来源", 1)
    para(doc, "本册所有数值均取自下表文件；派生量均给出定义式。", 10)
    table(doc, ["文件", "内容", "条数"],
          [["results/r4_round2.jsonl", "r=4 第 2 轮全部评估点（含 weights 字段）", str(len(r4))],
           ["results/r1_round2.jsonl", "r=1 第 2 轮全部评估点", str(len(r1))],
           ["results/three_ways.jsonl", "三模型 × 四口径的 ppl / top-1 / top-5", "3 条"],
           ["results/wa_r4_final.json", "r=4 最终权重、嵌入秩、逐层行有效秩", "1 条"],
           ["results/wa_r1_final.json", "r=1 最终同口径量", "1 条"],
           ["results/fig_final_*.png", "第 2 轮 ppl / top-1 / top-5 曲线", "3 张"],
           ["logs/r4_round2.log", "训练日志（含最终一行）", "—"]],
          widths=[5.0, 9.0, 2.4], font=9)
    para(doc, "记号：ppl = exp(val_loss)；新数据量（M）= (step − 起点步) × 87,040 / 1e6，"
              "其中 r=1 起点 10,134、r=4 起点 9,884。", 9.5,
         color=(0x55, 0x55, 0x55))

    # ---------------- 1 配置
    heading(doc, "1  训练配置与产物", 1)
    table(doc, ["项", "取值"],
          [["d / blocks / heads / GQA 组 / head_dim", "512 / 8 / 8 / 2 / 64"],
           ["SwiGLU inter / RoPE θ / eps / vocab", "1408 / 1e6 / 1e-5 / 6400"],
           ["有效批次", "16 × 16 × 340 = 87,040 token / 优化步"],
           ["优化器 / 精度 / 梯度裁剪", "AdamW（fused）/ bf16 autocast / 1.0"],
           ["学习率", "5e-4 · 余弦退火（每轮 1 个周期），最低 5e-5"],
           ["seed", "42"],
           ["r=4 可训练参数", "{}".format("{:,}".format(r4[-1]["params"]))],
           ["r=1 可训练参数", "{}".format("{:,}".format(r1[-1]["params"]))],
           ["评估集", "docs_full2_val 前 960 篇，111,802 个非 pad token"],
           ["评估频率", "每 57 个优化步"]],
          widths=[5.6, 10.6], font=9)

    heading(doc, "1.1  两轮训练", 2)
    table(doc, ["轮次", "模型", "初始化", "步数区间", "新数据量", "secs 末值", "折合 min"],
          [["第 1 轮", "r=1", "随机初始化", "1 → 10,134", "882M",
            "{:,.1f}".format(a1[-1]["secs"]), "{:.1f}".format(a1[-1]["secs"] / 60)],
           ["第 1 轮", "r=4", "随机初始化", "1 → 9,597（含重启）", "835M",
            "{:,.1f}".format(a4[-1]["secs"]), "{:.1f}".format(a4[-1]["secs"] / 60)],
           ["第 2 轮", "r=1", "第 1 轮最终权重", "10,134 → 29,954", "1725M",
            "{:,.1f}".format(r1[-1]["secs"]), "{:.1f}".format(r1[-1]["secs"] / 60)],
           ["第 2 轮", "r=4", "第 1 轮最终权重", "9,884 → 29,703", "1725M",
            "{:,.1f}".format(r4[-1]["secs"]), "{:.1f}".format(r4[-1]["secs"] / 60)]],
          widths=[1.8, 1.4, 3.4, 3.6, 2.2, 2.4, 2.2], font=8.5)
    para(doc, "secs 为日志记录的累计秒数；两次重启（torch.compile 预热）会让该计数从重启点重新累计，"
              "故 r=4 第 1 轮的 secs 仅代表重启后的那一段。", 9,
         color=(0x55, 0x55, 0x55))

    heading(doc, "1.2  检查点与日志末行", 2)
    table(doc, ["项", "值"],
          [["r=4 第 2 轮检查点", "ckpt/r4_round2.pt（step 29,703，312,796,026 B）"],
           ["r=1 第 2 轮检查点", "ckpt/r1_round2.pt（step 29,954，310,564,538 B）"],
           ["日志最终行 val_loss", "{:.4f}".format(f4["val_loss"])],
           ["日志最终行 ppl / top-1 / top-5", "{:.4f} / {:.4f}% / {:.4f}%".format(
               f4["ppl"], f4["top1"] * 100, f4["top5"] * 100)],
           ["日志最终行 w", "[{:.4f}, {:.4f}, {:.4f}, {:.4f}]".format(*wfin)],
           ["日志最终行 n_eval", "{:,}".format(f4["n_eval"])]],
          widths=[5.0, 11.2], font=9)

    # ---------------- 2 终值
    heading(doc, "2  四套口径终值", 1)
    para(doc, "三模型在同一脚本、同一批文档、同一协议（单篇 / BOS…EOS / 补 pad 到 340 / "
              "pad 位不计入）下测得。官方模型为 pretrain_512.pth，其纯中文留出复现值 "
              "{:.3f}。".format(off_["纯中文留出"]["ppl"]), 10)
    rows = []
    for name in SETNAMES:
        o, a, b = off_[name], r1w[name], r4w[name]
        rows.append([name,
                     "{:.3f}".format(o["ppl"]),
                     "{:.3f} / {:.2f}% / {:.2f}%".format(
                         a["ppl"], a["top1"] * 100, a["top5"] * 100),
                     "{:.3f} / {:.2f}% / {:.2f}%".format(
                         b["ppl"], b["top1"] * 100, b["top5"] * 100)])
    table(doc, ["口径", "官方 ppl", "r=1  ppl / top-1 / top-5",
                "r=4  ppl / top-1 / top-5"],
          rows, widths=[4.0, 2.4, 4.8, 4.8], font=8.5)
    para(doc, "官方模型未测 top-1 / top-5（原脚本未输出）。各口径的篇数与 token 数：", 9.5)
    table(doc, ["口径", "篇数", "token 数"],
          [[n, str(off_[n]["n_docs"]), "{:,}".format(off_[n]["n_tok"])] for n in SETNAMES],
          widths=[5.0, 3.0, 4.0], font=9)

    heading(doc, "2.1  两个模型的终值与峰值", 2)
    table(doc, ["项", "r=1", "r=4"],
          [["最终 ppl", "{:.4f}".format(f1["ppl"]), "{:.4f}".format(f4["ppl"])],
           ["最终 top-1", "{:.4f}%".format(f1["top1"] * 100),
            "{:.4f}%".format(f4["top1"] * 100)],
           ["最终 top-5", "{:.4f}%".format(f1["top5"] * 100),
            "{:.4f}%".format(f4["top5"] * 100)],
           ["最小 ppl", "{:.4f} @ step {}".format(
               min(z["ppl"] for z in r1), min(r1, key=lambda z: z["ppl"])["step"]),
            "{:.4f} @ step {}".format(
                min(z["ppl"] for z in r4), min(r4, key=lambda z: z["ppl"])["step"])],
           ["最大 top-1", "{:.4f}% @ step {}".format(
               max(z["top1"] for z in r1) * 100,
               max(r1, key=lambda z: z["top1"])["step"]),
            "{:.4f}% @ step {}".format(
                max(z["top1"] for z in r4) * 100,
                max(r4, key=lambda z: z["top1"])["step"])],
           ["最大 top-5", "{:.4f}% @ step {}".format(
               max(z["top5"] for z in r1) * 100,
               max(r1, key=lambda z: z["top5"])["step"]),
            "{:.4f}% @ step {}".format(
                max(z["top5"] for z in r4) * 100,
                max(r4, key=lambda z: z["top5"])["step"])],
           ["最终 train_ppl", "{:.3f}".format(f1["train_ppl"]),
            "{:.3f}".format(f4["train_ppl"])],
           ["train_ppl 最小值", "{:.3f}".format(min(z["train_ppl"] for z in r1)),
            "{:.3f}".format(min(z["train_ppl"] for z in r4))],
           ["评估点数", str(len(r1)), str(len(r4))]],
          widths=[3.6, 5.6, 5.6], font=9)


    # ---------------- 3 配对
    heading(doc, "3  逐点配对差值（派生量）", 1)
    para(doc, "配对规则：对 r=4 的每个评估点，按其「新数据量」在 r=1 中找最接近的一点，"
              "要求两者新数据量之差 ≤ 4M。差值定义 Δ = r=4 − r=1。"
              "ppl 单位无量纲，top-1 / top-5 单位为百分点（pp）。", 10)
    table(doc, ["集合", "配对数", "说明"],
          [["全部可配对", str(len(pairs)),
            "含 4 个新数据量 < 100M 的点（\u0394ppl 分别为 {}）".format(
                "、".join("{:+.3f}".format(v) for _, v in cold))],
           ["剔除 < 100M", str(len(warm)), "下表所用集合"]],
          widths=[3.4, 2.4, 10.4], font=9)

    def desc(d):
        return [str(len(d)), "{:+.4f}".format(st.mean(d)),
                "{:+.4f}".format(st.median(d)), "{:+.4f}".format(min(d)),
                "{:+.4f}".format(max(d)),
                "{}".format(sum(1 for x in d if x < 0)),
                "{}".format(sum(1 for x in d if x > 0)),
                "{}".format(sum(1 for x in d if x == 0))]

    table(doc, ["指标", "n", "均值", "中位", "最小", "最大", "负值数", "正值数", "零值"],
          [["Δppl"] + desc(dp), ["Δtop-1 (pp)"] + desc(d1), ["Δtop-5 (pp)"] + desc(d5)],
          widths=[3.0, 1.4, 2.2, 2.2, 2.2, 2.2, 1.7, 1.7, 1.2], font=8.5)

    heading(doc, "3.1  按新数据量分箱", 2)
    rows = []
    for lo in range(100, 1900, 200):
        seg = [p for p in warm if lo <= p[0] < lo + 200]
        if not seg:
            continue
        rows.append(["{}-{}M".format(lo, lo + 200), len(seg),
                     "{:+.4f}".format(st.mean([z["ppl"] - a["ppl"] for _, a, z in seg])),
                     "{:+.4f}".format(st.mean([(z["top1"] - a["top1"]) * 100 for _, a, z in seg])),
                     "{:+.4f}".format(st.mean([(z["top5"] - a["top5"]) * 100 for _, a, z in seg]))])
    table(doc, ["区间", "点数", "Δppl 均值", "Δtop-1 均值 (pp)", "Δtop-5 均值 (pp)"],
          rows, widths=[3.4, 2.0, 3.4, 3.6, 3.6], font=9)

    heading(doc, "3.2  对「新数据量」的一元线性回归", 2)
    para(doc, "模型：Δ = a + b·(新数据量)；下表 b 以每 100M 为单位，"
              "SE 为 b 的标准误（OLS，n−2 自由度）。", 9.5)
    table(doc, ["因变量", "斜率 b /100M", "SE", "b/SE", "截距 a", "n"],
          [["Δppl", "{:+.5f}".format(slp * 100), "{:.5f}".format(sep * 100),
            "{:+.2f}".format(slp / sep), "{:+.4f}".format(
                st.mean(dp) - slp * st.mean(xs)), str(nreg)],
           ["Δtop-1 (pp)", "{:+.5f}".format(sl1 * 100), "{:.5f}".format(se1 * 100),
            "{:+.2f}".format(sl1 / se1), "{:+.4f}".format(
                st.mean(d1) - sl1 * st.mean(xs)), str(nreg)],
           ["Δtop-5 (pp)", "{:+.5f}".format(sl5 * 100), "{:.5f}".format(se5 * 100),
            "{:+.2f}".format(sl5 / se5), "{:+.4f}".format(
                st.mean(d5) - sl5 * st.mean(xs)), str(nreg)]],
          widths=[3.2, 3.0, 2.4, 2.0, 2.6, 1.4], font=9)


    # ---------------- 4 权重与秩
    heading(doc, "4  残差读出权重与行有效秩", 1)
    heading(doc, "4.1  weights 字段随新数据量的变化（原始记录，每 200M 取一点）", 2)
    para(doc, "weights 字段为每个评估点记录的 4 行等效权重；"
              "‖w‖ 由该点 weights 直接计算。", 9.5)
    table(doc, ["新数据量 M", "w₁", "w₂", "w₃", "w₄", "‖w‖"], wrows,
          widths=[3.2, 2.6, 2.6, 2.6, 2.6, 2.6], font=9)

    heading(doc, "4.2  最终读出参数（来自 wa_r4_final.json）", 2)
    table(doc, ["量", "值"],
          [["gate t", "[{:+.4f}, {:+.4f}, {:+.4f}]".format(*wa4["gate"])],
           ["w", "[{:+.4f}, {:+.4f}, {:+.4f}, {:+.4f}]".format(*wa4["w"])],
           ["‖w‖", "{:.4f}".format(wa4["w_norm"])],
           ["α = 1 − w₁", "{:.4f}".format(wa4["alpha"])],
           ["β = w₃ + w₄", "{:.4f}".format(wa4["beta"])],
           ["γ = w₄", "{:.4f}".format(wa4["gamma"])],
           ["检查点 step", str(wa4["step"])]],
          widths=[5.0, 11.2], font=9)

    heading(doc, "4.3  逐层行有效秩与行间余弦（r=4 最终，4 篇验证文档、每篇约 100 个位置）", 2)
    para(doc, "行有效秩 = (Σσ)² / Σσ²，其中 σ 为该 token 上 r×d 激活矩阵的奇异值；"
              "上限 r=4。行间余弦 = 各对行向量余弦相似度的均值。", 9.5)
    rows = [[str(i), "{:.4f}".format(z["effrank"]), "{:.4f}".format(z["cos"])]
            for i, z in enumerate(wa4["layers"])]
    rows.append(["均值", "{:.4f}".format(wa4["row_effrank_mean"]),
                 "{:.4f}".format(st.mean([z["cos"] for z in wa4["layers"]]))])
    table(doc, ["层", "行有效秩", "行间余弦"], rows,
          widths=[3.0, 4.0, 4.0], font=9)

    heading(doc, "4.4  其他结构量", 2)
    table(doc, ["量", "r=1", "r=4"],
          [["嵌入矩阵有效秩（512 维）",
            "{:.2f}".format(wa1["emb_effrank"]),
            "{:.2f}".format(wa4["emb_effrank"])],
           ["嵌入前 10 / 50 / 100 奇异值能量占比",
            " / ".join("{:.1f}%".format(x * 100) for x in wa1["emb_energy"]),
            " / ".join("{:.1f}%".format(x * 100) for x in wa4["emb_energy"])],
           ["row_emb 有效秩", "{:.4f}".format(wa1["row_emb_effrank"]),
            "{:.4f}".format(wa4["row_emb_effrank"])],
           ["第 4 层 B（r×r×d 展平）有效秩", "—",
            "{:.4f}".format(wa4["B_effrank"])]],
          widths=[6.0, 5.0, 5.0], font=9)


    # ---------------- 5 曲线
    heading(doc, "5  第 2 轮曲线（原始评估点，未插值）", 1)
    fig(doc, "fig_final_ppl.png", "图 1  验证集 ppl")
    fig(doc, "fig_final_top1.png", "图 2  top-1 正确率（%）")
    fig(doc, "fig_final_top5.png", "图 3  top-5 正确率（%）")

    # ---------------- 6 算力换算
    heading(doc, "6  算力换算（计算值）", 1)
    para(doc, "每 token 乘加次数（MACs），L=340、d=512、inter=1408、H=8、G=2、hd=64、V=6400。", 9.5)
    table(doc, ["部分", "r=1 (M MACs/token)", "r=4 (M MACs/token)", "公式"],
          [["MLP（SwiGLU）", "{:.4f}".format(m1[0] / 1e6),
            "{:.4f}".format(m4[0] / 1e6), "3·d·inter·r"],
           ["QKV + O 投影", "{:.4f}".format(m1[1] / 1e6),
            "{:.4f}".format(m4[1] / 1e6), "(d² + 2·d·G·hd + d²)·r"],
           ["注意力（r² 张图）", "{:.4f}".format(m1[2] / 1e6),
            "{:.4f}".format(m4[2] / 1e6), "2·L·H·hd·r²"],
           ["读出层", "{:.4f}".format(m1[3] / 1e6),
            "{:.4f}".format(m4[3] / 1e6), "r·d·V"],
           ["合计", "{:.4f}".format(t1 / 1e6), "{:.4f}".format(t4 / 1e6),
            "比值 {:.4f}".format(t4 / t1)]],
          widths=[4.4, 3.6, 3.6, 4.6], font=9)

    # 实测吞吐：r=4 由日志 secs 字段两端点算；r=1 用日志同期同样方式
    sp4 = (r4[-1]["secs"] - r4[0]["secs"]) / (r4[-1]["step"] - r4[0]["step"])
    sp1 = (r1[-1]["secs"] - r1[0]["secs"]) / (r1[-1]["step"] - r1[0]["step"])
    tps1 = TOK / sp1
    tps4 = TOK / sp4
    tf1 = 2 * t1 * tps1 / 1e12
    tf4 = 2 * t4 * tps4 / 1e12
    PEAK = 125.0

    para(doc, "实测吞吐由日志 secs 字段两端点差分得到（秒/步），再乘以 87,040 token/步。", 9.5)
    table(doc, ["项", "r=1", "r=4"],
          [["秒 / 优化步（两端点差分）", "{:.4f}".format(sp1), "{:.4f}".format(sp4)],
           ["token / 秒", "{:.0f}".format(tps1), "{:.0f}".format(tps4)],
           ["TFLOP/s = 2 × MACs × token/s", "{:.4f}".format(tf1), "{:.4f}".format(tf4)],
           ["A10 bf16 峰值 (TFLOP/s)", "{:.0f}".format(PEAK), "{:.0f}".format(PEAK)],
           ["比值 = 实际 / 峰值", "{:.4f}%".format(tf1 / PEAK * 100),
            "{:.4f}%".format(tf4 / PEAK * 100)],
           ["墙钟比（r=4 / r=1）", "—", "{:.4f}".format(sp4 / sp1)],
           ["算力比（MACs）", "—", "{:.4f}".format(t4 / t1)]],
          widths=[6.0, 4.8, 4.8], font=9)

    # ---------------- 附录（横排）
    landscape_section(doc)
    heading(doc, "附录 A  r=4 全部 {} 个评估点（原始记录）".format(len(r4)), 1)
    para(doc, "字段直接取自 r4_round2.jsonl；gap = train_ppl − ppl。", 9)

    def point_rows(rows, off):
        out = []
        for z in rows:
            out.append([str(z["step"]),
                        "{:.1f}".format(mm(z, off)),
                        "{:.4f}".format(z["val_loss"]),
                        "{:.4f}".format(z["ppl"]),
                        "{:.2f}".format(z["top1"] * 100),
                        "{:.2f}".format(z["top5"] * 100),
                        "{:.4f}".format(z["train_ppl"]),
                        "{:+.4f}".format(z["train_ppl"] - z["ppl"]),
                        "{:.3e}".format(z["lr"])])
        return out

    HDR = ["step", "新数据M", "val_loss", "ppl", "top-1%", "top-5%",
           "train_ppl", "gap", "lr"]
    W = [2.0, 2.2, 2.4, 2.2, 2.0, 2.0, 2.4, 2.0, 2.6]
    table(doc, HDR, point_rows(r4, OFF4), widths=W, font=7)

    heading(doc, "附录 B  r=1 全部 {} 个评估点（原始记录）".format(len(r1)), 1)
    para(doc, "字段直接取自 r1_round2.jsonl；r=1 无 weights 字段。", 9)
    table(doc, HDR, point_rows(r1, OFF1), widths=W, font=7)

    doc.save(OUT)
    print("  已保存 ->", OUT)

    if os.path.exists(OLD):
        os.remove(OLD)
        print("  已删除含结论的旧报告 ->", OLD)
    print("  段落 {} · 表格 {} · 图片 {}".format(
        len(doc.paragraphs), len(doc.tables), len(doc.inline_shapes)))


if __name__ == "__main__":
    main()
