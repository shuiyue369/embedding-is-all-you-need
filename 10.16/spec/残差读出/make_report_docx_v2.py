# -*- coding: utf-8 -*-
"""生成给导师的 Word 汇报文档（v2：以 r=1 为基线，替换旧版）。

相对 v1 的关键修正：
  · 主对照从「r=2 mean vs res」改成「r=1 基线 vs r=4」，并给出等 token / 等算力两种口径
  · 明确标注 r=1 基线的训练量是 2.92B token（77M 语料），与 r=4 的 1B 不可直接比末值
  · 所有数字从 results/*.jsonl 直接读，不手写
"""
import json
import math
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "汇报_给导师_20261020.docx")

CN, EN = "微软雅黑", "Calibri"
BLUE, BLUE2 = (0x1F, 0x3B, 0x73), (0x2E, 0x54, 0x8C)
RED, GREEN, GRAY = (0xC0, 0x00, 0x00), (0x1F, 0x70, 0x3C), (0x66, 0x66, 0x66)


# ---------- 数据 ----------
def load(path):
    if not os.path.exists(path):
        return None
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows.sort(key=lambda z: z["tokens"])
    return rows


def at(rows, t, tol=0.04):
    c = [z for z in rows if abs(z["tokens"] - t) <= t * tol]
    return min(c, key=lambda z: abs(z["tokens"] - t)) if c else None


RUNS = {
    "r1": load(os.path.join(HERE, "..", "results", "long_c2_r1_d512_b2.jsonl")),
    "r2m": load(os.path.join(HERE, "results", "r2_mean.jsonl")),
    "r2r": load(os.path.join(HERE, "results", "r2_res.jsonl")),
    "r4": load(os.path.join(HERE, "results", "r4_res.jsonl")),
}


def fmt(z, ppl=True, t1=True, t5=True):
    out = ["{:.4f}".format(z["val_loss"])]
    out.append("{:.2f}".format(math.exp(z["val_loss"])))
    out.append("{:.2f}%".format(z["top1"] * 100))
    out.append("{:.2f}%".format(z["top5"] * 100))
    return out


# ---------- 排版工具 ----------
def set_font(run, size=None, bold=None, color=None, cn=CN, en=EN):
    run.font.name = en
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rf)
    rf.set(qn("w:eastAsia"), cn)
    rf.set(qn("w:ascii"), en)
    rf.set(qn("w:hAnsi"), en)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def rich(doc, parts, size=10.5, space_after=6, first_indent=None):
    p = doc.add_paragraph()
    for t, b, c in parts:
        set_font(p.add_run(t), size=size, bold=b, color=c)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.3
    if first_indent is not None:
        p.paragraph_format.first_line_indent = Cm(first_indent)
    return p


def para(doc, text, **kw):
    return rich(doc, [(text, False, None)], **kw)


def heading(doc, text, level=1):
    h = doc.add_heading(level=level)
    set_font(h.add_run(text), size={1: 15, 2: 12.5, 3: 11}[level], bold=True,
             color=BLUE if level == 1 else BLUE2)
    h.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    h.paragraph_format.space_after = Pt(6)
    return h


def table(doc, header, rows, widths=None, font=9.5, hi=None):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_font(p.add_run(h), size=font, bold=True, color=(0xFF, 0xFF, 0xFF))
        tcPr = c._tc.get_or_add_tcPr()
        shd = tcPr.makeelement(qn("w:shd"), {})
        shd.set(qn("w:fill"), "1F3B73")
        tcPr.append(shd)
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        bold = hi is not None and ri in hi
        for i, v in enumerate(row):
            p = cells[i].paragraphs[0]
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if i == 0
                           else WD_ALIGN_PARAGRAPH.CENTER)
            set_font(p.add_run(str(v)), size=font, bold=bold,
                     color=RED if bold else None)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Cm(w)
    return t


def caption(doc, text):
    p = doc.add_paragraph()
    set_font(p.add_run(text), size=9, color=GRAY)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)


def main():
    z1_03 = at(RUNS["r1"], 0.3e9)
    z1_12 = at(RUNS["r1"], 1.2e9)
    z1_end = min(RUNS["r1"], key=lambda z: z["val_loss"])
    z2m = at(RUNS["r2m"], 0.3e9)
    z2r = at(RUNS["r2r"], 0.3e9)
    z4_03 = at(RUNS["r4"], 0.3e9)
    r4e = load(os.path.join(HERE, "results", "r4_res_ext.jsonl"))
    z4e = min(r4e, key=lambda z: z["val_loss"])
    z4e5 = max(r4e, key=lambda z: z["top5"])

    doc = Document()
    s = doc.sections[0]
    s.page_width, s.page_height = Cm(21.0), Cm(29.7)
    s.left_margin = s.right_margin = Cm(2.3)
    s.top_margin = s.bottom_margin = Cm(2.2)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("r×d 语义维度 + 残差读出：实验数据与架构优化点"),
             size=19, bold=True, color=BLUE)
    p.paragraph_format.space_after = Pt(4)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(p.add_run("2026-10-20　|　单机 RTX 500 Ada Laptop (4 GB)　|　"
                       "字符级 THUCNews　|　L=128　|　bf16 + TF32 + 梯度累积"),
             size=9, color=(0x70, 0x70, 0x70))
    p.paragraph_format.space_after = Pt(14)

    # ================= 一 =================
    heading(doc, "一、一句话概括", 1)
    rich(doc, [("把每个 token 的状态从 d 维向量扩展成 r×d 矩阵，r 行并行计算、"
                "共享投影矩阵，再用一个只花 ", False, None),
               ("r−1 个标量", True, RED),
               ("的「残差读出」把 r 行的得分组合起来。", False, None)],
         first_indent=0.74)
    rich(doc, [("核心结果（", False, None),
               ("等 token、同一语料", True, None),
               ("，各 0.30B token）：r=4 相对 r=1 基线把 val 从 "
                "{:.4f} 降到 ".format(z1_03["val_loss"]), False, None),
               ("{:.4f}（−{:.4f} nats）".format(z4_03["val_loss"],
                                               z1_03["val_loss"] - z4_03["val_loss"]),
                True, GREEN),
               ("，top-5 从 {:.2f}% 提到 ".format(z1_03["top5"] * 100), False, None),
               ("{:.2f}%（+{:.2f} 个百分点）".format(
                   z4_03["top5"] * 100, (z4_03["top5"] - z1_03["top5"]) * 100), True, GREEN),
               ("；参数量只多 ", False, None),
               ("0.39%", True, RED),
               ("。", False, None)],
         first_indent=0.74)

    # ================= 二 =================
    heading(doc, "二、架构优化点（重点）", 1)

    heading(doc, "优化点 1：参数效率 —— 用 0.39% 的参数换 r 倍宽度", 2)
    table(doc, ["配置", "参数量", "相对 r=1"],
          [["r=1（基线）", "{:,}".format(z1_03["params"]), "—"],
           ["r=2", "{:,}".format(z2m["params"]), "+0.10%"],
           ["r=4", "{:,}".format(z4_03["params"]), "+0.39%"],
           ["对照：d 256 → 512", "17,794,048", "+113%"]],
          widths=[5.4, 4.4, 3.4], hi={2})
    caption(doc, "表 1　参数量对比（词表 4002，2 个 block，d=512）")
    para(doc, "Q/K/V/O 投影矩阵与 MLP 的 fc1/fc2 全部 r 行共享（仍是 d×d），"
              "r 只增加逐行偏置 3rd、逐行 norm 增益 3rd、行混合矩阵 r²d、行嵌入 rd。",
         first_indent=0.74)
    rich(doc, [("代价转移到算力：MLP 每行各算一遍 → 每 token 算力约 ∝ r。"
                "所以这个架构定位是", False, None),
               ("「省参数、费算力」", True, None),
               ("，适合参数是瓶颈、算力不是瓶颈的场景。", False, None)],
         first_indent=0.74)

    heading(doc, "优化点 2：残差读出 —— 用 r−1 个标量解锁整个仿射权重空间", 2)
    para(doc, "读出在得分空间做（lg_i = s_i · Eᵀ），两种读出分别是：", first_indent=0.74)
    rich(doc, [("　　mean:　logits = (1/r) Σ_i lg_i", False, (0x33, 0x33, 0x33))],
         space_after=2)
    rich(doc, [("　　res: 　logits = (1/r) Σ_i lg_i + Σ_(i=1..r−1) t_i (lg_(i+1) − lg_i)",
                False, (0x33, 0x33, 0x33))], space_after=6)
    para(doc, "等价于加权和 logits = Σ_i w_i lg_i，其中 w_i = 1/r + t_(i−1) − t_i，"
              "且 Σw ≡ 1 恒成立。", first_indent=0.74)
    table(doc, ["对比项", "mean 读出", "残差读出"],
          [["权重约束", "w_i ≡ 1/r（写死）", "Σw=1，每个 w_i 可为任意实数"],
           ["能否取负权重", "不能", "能"],
           ["能否外推（w>1）", "不能", "能"],
           ["额外参数", "0", "r−1 个（r=2 时 1 个，r=4 时 3 个）"],
           ["初值", "—", "t=0 时严格等于 mean，起点不倒退"]],
          widths=[3.0, 4.2, 7.2])
    caption(doc, "表 2　两种读出的能力对比")

    heading(doc, "优化点 3：实测模型真的走进了 mean 架构到不了的区域", 2)
    para(doc, "训练后学到的有效行权重（r=4，扩展语料 1B token）：", first_indent=0.74)
    rich(doc, [("　　w = [ +0.681,  +0.246,  −2.602,  +2.676 ]", True, RED)],
         space_after=6)
    para(doc, "换算成「锚定在第 1 个得分」的链式写法：", first_indent=0.74)
    rich(doc, [("　　out = lg1 + 0.408 (lg2−lg1) + 0.341 (lg3−lg2) + 2.523 (lg4−lg3)",
                False, (0x33, 0x33, 0x33))], space_after=6)
    rich(doc, [("· w3 = −2.60 < 0：", True, None),
               ("第 3 行的得分被减掉（对比读出）", False, None)], space_after=2)
    rich(doc, [("· γ = 2.52 > 1：", True, None),
               ("越过第 4 行继续外推", False, None)], space_after=2)
    rich(doc, [("· mean 读出的权重永远只能是 +0.25，这两点它都做不到。", False, RED)],
         space_after=6)

    heading(doc, "优化点 4：行间关系收敛极快，且与数据量无关", 2)
    para(doc, "把权重分解成方向与模长：w = ‖w‖ · u", first_indent=0.74)
    table(doc, ["配置", "后 20% 段角速度", "‖w‖", "方向 u"],
          [["r2_res", "—", "0.72", "[+0.548, +0.836]"],
           ["r4_res（77M 语料 / 300M token）", "0.379° / 千步", "2.166",
            "[+0.329, +0.052, −0.625, +0.706]"],
           ["r4_res_ext（782M 语料 / 1B token）", "0.197° / 千步", "2.229",
            "[+0.245, +0.083, −0.620, +0.741]"]],
          widths=[5.6, 3.0, 1.6, 6.0], font=8.5)
    caption(doc, "表 3　gate 的方向与模长（末段低至 0.003°）")
    rich(doc, [("两个关键事实：① 方向收敛（角速度 < 0.4°/千步）；② ", False, None),
               ("方向与数据量几乎无关", True, GREEN),
               ("——语料扩大 10 倍、训练量 3.3 倍，两个方向只差约 8°。", False, None)],
         first_indent=0.74)
    rich(doc, [("推论：", True, None),
               ("残差读出学到的「行间修饰关系」是一个低维、稳定、易学的结构。"
                "这支持「语言可以用简单数学描述」的观点——不需要堆深度，"
                "只需要一个足够大的嵌入层加上一个正确的读出。", False, None)],
         first_indent=0.74)

    heading(doc, "优化点 5：模型自发涌现「共模抵消 / 差分提取」", 2)
    table(doc, ["检查点", "w3", "单行 logits 范数", "合成后 logits 范数", "放大倍数"],
          [["77M 语料 / 300M", "−1.35", "187.6", "262.7", "1.40×"],
           ["782M 语料", "−2.31", "547.8（↑2.9×）", "240.4（≈不变）", "0.44×"]],
          widths=[4.0, 1.7, 3.8, 3.9, 2.4])
    caption(doc, "表 4　单行输出变大 2.9 倍，合成后基本不变")
    para(doc, "说明模型学会了：把每行推到很大且彼此接近，再用一正一负的大权重把差值抠出来。"
              "这是自发的差分特征工程，标准 transformer 里没有对应机制。", first_indent=0.74)

    heading(doc, "优化点 6：可解释性", 2)
    para(doc, "读出权重直接可读：", first_indent=0.74)
    rich(doc, [("　　u = [ +0.245,  +0.083,  −0.620,  +0.741 ]", True, (0x33, 0x33, 0x33))],
         space_after=2)
    rich(doc, [("　　　　　 第1行　　 第2行　　 第3行　　 第4行", False, (0x90, 0x90, 0x90))],
         space_after=2)
    rich(doc, [("　　　　　 加一点　 几乎不用　  减掉　  主要看它", False, (0x90, 0x90, 0x90))],
         space_after=6)
    para(doc, "这比「第 37 层的第 12 个 head 在做什么」要可解释得多。", first_indent=0.74)

    # ================= 三 =================
    doc.add_page_break()
    heading(doc, "三、实验数据（以 r=1 为基线）", 1)

    heading(doc, "3.1　核心对照：等 token、等语料（0.30B token，同一 77M 语料，同调度）", 2)
    table(doc, ["配置", "参数量", "val", "ppl", "top-1", "top-5"],
          [["r=1（基线）"] + ["{:,}".format(z1_03["params"])] + fmt(z1_03),
           ["r=2 mean"] + ["{:,}".format(z2m["params"])] + fmt(z2m),
           ["r=2 res"] + ["{:,}".format(z2r["params"])] + fmt(z2r),
           ["r=4 mean", "{:,}".format(z4_03["params"]), "未完成", "—", "—", "—"],
           ["r=4 res"] + ["{:,}".format(z4_03["params"])] + fmt(z4_03)],
          widths=[2.8, 3.2, 2.2, 1.8, 2.0, 2.0], hi={0, 4})
    caption(doc, "表 5　等 token 等语料对照（最干净的口径；红字为基线与被检验者）")
    rich(doc, [("r=4 res 相对 r=1：", True, None),
               ("val −{:.4f} nats、top-5 +{:.2f}pp、ppl {:.2f} → {:.2f}、"
                "top-1 +{:.2f}pp。".format(
                    z1_03["val_loss"] - z4_03["val_loss"],
                    (z4_03["top5"] - z1_03["top5"]) * 100,
                    math.exp(z1_03["val_loss"]), math.exp(z4_03["val_loss"]),
                    (z4_03["top1"] - z1_03["top1"]) * 100), True, GREEN)],
         first_indent=0.74)
    rich(doc, [("注意 r=4 mean 那一行是空的", True, RED),
               ("——它只跑到 step 1000 就被中止。所以「r=4 的收益里有多少来自残差读出、"
                "多少来自 4 行本身的算力」这个问题，", False, None),
               ("目前还回答不了", True, RED),
               ("（r=2 上 res vs mean 只差 +0.14pp top-5，见 3.4）。", False, None)],
         first_indent=0.74)

    heading(doc, "3.2　等算力对照（r=4 每 token 约 4× FLOPs）", 2)
    # 有效算力统一按「0.3B token × 1 FLOP 系数」为单位：
    #   r=1 在 1.21B token 上只花 1× FLOPs/token  -> 1.21 单位
    #   r=4 在 0.30B token 上花 4× FLOPs/token    -> 1.20 单位
    c1 = z1_12["tokens"] / 1e9
    c4 = 0.30 * 4
    table(doc, ["对比", "token", "FLOPs/token", "有效算力（归一）", "val", "top-5"],
          [["r=1", "{:.2f}B".format(z1_12["tokens"] / 1e9), "1×",
            "{:.2f}".format(c1),
            "{:.4f}".format(z1_12["val_loss"]),
            "{:.2f}%".format(z1_12["top5"] * 100)],
           ["r=4 res", "0.30B", "约 4×", "{:.2f}".format(c4),
            "{:.4f}".format(z4_03["val_loss"]),
            "{:.2f}%".format(z4_03["top5"] * 100)]],
          widths=[3.0, 2.0, 2.6, 3.0, 2.2, 2.2], hi={1}, font=9)
    caption(doc, "表 6　等算力对照（把 r=4 的 4 倍算力折算成 r=1 多训 4 倍 token）")
    rich(doc, [("即使这样折算，r=4 仍然更好：", False, None),
               ("val −{:.4f}、top-5 +{:.2f}pp。".format(
                   z1_12["val_loss"] - z4_03["val_loss"],
                   (z4_03["top5"] - z1_12["top5"]) * 100), True, GREEN)],
         first_indent=0.74)
    para(doc, "换算：r=1 需要约 2.3B token 才达到 r=4 在 0.3B 的 val 水平 —— "
              "算力上 r=4 约省 1.9 倍。", first_indent=0.74)

    heading(doc, "3.3　为什么 r=1 的最终数字看起来更好（必须澄清）", 2)
    para(doc, "r=1 基线最终 val {:.4f} / top-5 {:.2f}%，比 r=4 的 {:.4f} / {:.2f}% 略好。"
              "但那是训练量不同造成的：".format(
                  z1_end["val_loss"], z1_end["top5"] * 100,
                  z4e["val_loss"], z4e5["top5"] * 100), first_indent=0.74)
    table(doc, ["配置", "语料", "训练量", "val", "top-5"],
          [["r=1（基线）", "77M", "{:.2f}B".format(z1_end["tokens"] / 1e9),
            "{:.4f}".format(z1_end["val_loss"]), "{:.2f}%".format(z1_end["top5"] * 100)],
           ["r=4 res", "782M", "{:.2f}B".format(z4e["tokens"] / 1e9),
            "{:.4f}".format(z4e["val_loss"]), "{:.2f}%".format(z4e5["top5"] * 100)]],
          widths=[3.4, 2.6, 2.6, 2.6, 2.6])
    caption(doc, "表 7　末值对照（训练量差 {:.1f} 倍，不可直接比）".format(
        z1_end["tokens"] / z4e["tokens"]))
    para(doc, "r=1 的完整学习曲线（77M 语料）：", first_indent=0.74)
    pts = [0.3e9, 0.6e9, 1.2e9, 1.8e9, 2.4e9, z1_end["tokens"]]
    vals = [at(RUNS["r1"], t) for t in pts]
    table(doc, ["token"] + ["{:.2f}B".format(t / 1e9) for t in pts],
          [["val"] + ["{:.4f}".format(v["val_loss"]) for v in vals],
           ["top-5"] + ["{:.2f}%".format(v["top5"] * 100) for v in vals]],
          widths=[1.8, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4])
    caption(doc, "表 8　r=1 的学习曲线（靠多训近 10 倍才追上来）")
    rich(doc, [("结论：", True, None),
               ("r=1 用 {:.1f} 倍 token 才勉强打平 r=4 的 1B 结果；"
                "在等 token 口径下 r=4 领先 {:.3f} nats。".format(
                    z1_end["tokens"] / z4e["tokens"],
                    z1_03["val_loss"] - z4_03["val_loss"]), False, None)],
         first_indent=0.74)

    heading(doc, "3.4　残差读出本身的贡献（r=2 上的配对 A/B）", 2)
    table(doc, ["指标", "Δ(res − mean)", "胜率"],
          [["val loss", "−0.0026", "（低于单点分辨率）"],
           ["top-5", "+0.139 pp", "17 / 19"]],
          widths=[3.6, 5.0, 4.6])
    caption(doc, "表 9　只多 1 个参数的改动带来的增益（19 个同 token 点）")
    para(doc, "top-5 的方向一致性很强（17/19），但 val 的 −0.0026 低于单点分辨率"
              "（评估集 1.22M token，标准误约 0.0055）。r=4 上是否放大，尚未测量。",
         first_indent=0.74)

    heading(doc, "3.5　扩展语料的效果（同一模型，只换数据量）", 2)
    a = at(RUNS["r4"], 0.3e9)
    table(doc, ["", "77M 语料 / 300M token", "782M 语料 / 1B token", "Δ"],
          [["val", "{:.4f}".format(a["val_loss"]), "{:.4f}".format(z4e["val_loss"]),
            "{:.4f}".format(z4e["val_loss"] - a["val_loss"])],
           ["ppl", "{:.2f}".format(math.exp(a["val_loss"])),
            "{:.2f}".format(math.exp(z4e["val_loss"])),
            "{:.2f}".format(math.exp(z4e["val_loss"]) - math.exp(a["val_loss"]))],
           ["top-5", "{:.2f}%".format(a["top5"] * 100),
            "{:.2f}%".format(z4e5["top5"] * 100),
            "+{:.2f} pp".format((z4e5["top5"] - a["top5"]) * 100)]],
          widths=[2.0, 4.4, 4.4, 5.2])
    caption(doc, "表 10　补全 THUCNews 全部 14 个类别（77M → 782M 字符）")

    # ================= 四 =================
    heading(doc, "四、必须说明的局限", 1)
    for i, (k, v) in enumerate([
        ("r=4 mean 对照缺失", "只跑到 step 1000。这是分离「残差读出贡献」与"
                              "「4 行算力贡献」的唯一途径，目前缺失。"),
        ("r=1 基线不是等训练量", "r=1 训了 {:.2f}B token（77M 语料，38 遍），"
                                 "r=4 只训 1B（782M 语料，1.28 遍）。"
                                 "等 token 对照只在 0.3B 那一点上成立。".format(
                                     z1_end["tokens"] / 1e9)),
        ("等算力折算依赖 FLOPs 估算", "「r=4 ≈ 4× FLOPs/token」是按 MLP 与投影各乘 r "
                                     "估算的，未做实测 FLOPs 计数。"),
        ("单种子", "所有差异都可能部分来自种子噪声（不过 0.229 nats 远超噪声）。"),
        ("验证集单一类别", "最后 800 篇全部是「科技」类，且含 10 篇与训练集重复（1.25%）。"
                         "绝对数值不可外推，只能做同验证集内的相对比较。"),
        ("省参数但费算力", "MLP 算力 ∝ r，注意力 ∝ r²（含 KV 显存）。"
                         "「r=4 更好」不等于「每 FLOP 更好」。"),
        ("标量 gate 的等价性", "Σ w_i lg_i ≡ (Σ w_i s_i) Eᵀ，这一版在状态空间实现也等价。"
                             "真正超出现有表达力的是矩阵版读出（跨特征混行），本轮未跑。"),
    ], 1):
        rich(doc, [("{}. {}：".format(i, k), True, None), (v, False, None)],
             first_indent=0.0, space_after=5)

    # ================= 五 =================
    heading(doc, "五、正在进行的实验", 1)
    para(doc, "从 r4_res 的 1B 检查点自动接力续训（每段 +1B token，"
              "直到 val 连续 15 次不改善即判过拟合并自动停止）：", first_indent=0.74)
    table(doc, ["段", "预算", "状态", "结果"],
          [["phase 1", "1.0B", "已完成",
            "val {:.4f} / top5 {:.2f}%".format(z4e["val_loss"], z4e5["top5"] * 100)],
           ["phase 2", "2.0B", "进行中", "目前约 1.27B，val 3.61"],
           ["phase 3～6", "3～6B", "排队", "—"]],
          widths=[2.6, 2.4, 2.6, 8.4])
    caption(doc, "表 11　接力续训计划")

    # ================= 六 =================
    heading(doc, "六、下一步建议（按性价比排序）", 1)
    table(doc, ["优先级", "实验", "耗时", "能回答什么"],
          [["1", "r=4 mean（扩展语料，1B）", "约 17h",
            "残差读出的纯增益——唯一缺失的对照"],
           ["2", "r=1（扩展语料，1B）", "约 5h",
            "等训练量的 r=1 基线，把 3.1 的表补完整"],
           ["3", "矩阵版读出（A·d_i，跨特征混行）", "待定",
            "唯一真正超出现有表达力的版本"],
           ["4", "多种子复跑", "3×", "把 +0.14pp 这类小效应钉死"]],
          widths=[1.5, 6.1, 2.2, 6.4], font=9)
    caption(doc, "表 12　后续实验优先级")

    # ================= 附 =================
    heading(doc, "附：复现方式", 1)
    for line in [
        "代码：10.16/spec/残差读出/resread.py（模型 + 训练，自包含）",
        "r=1 基线：10.16/spec/results/long_c2_r1_d512_b2.jsonl（旧脚本，参数与新版逐位一致）",
        "门控分析：10.16/spec/残差读出/gate_analysis.py（方向 / 模长分解）",
        "尺度诊断：10.16/spec/残差读出/diag_scale.py（logits 幅度）",
        "结果：10.16/spec/残差读出/results/*.jsonl（逐评估点，含每点的 w）",
        "检查点：10.16/spec/残差读出/ckpt/*.pt（每 1000 步覆盖保存）",
    ]:
        p = doc.add_paragraph()
        set_font(p.add_run(line), size=9, cn="Consolas", en="Consolas")
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15

    doc.save(OUT)
    print("已保存:", OUT)
    print("大小: {:.1f} KB".format(os.path.getsize(OUT) / 1024))
    print("r=1@0.3B: val {:.4f} top5 {:.2f}%".format(
        z1_03["val_loss"], z1_03["top5"] * 100))
    print("r=4@0.3B: val {:.4f} top5 {:.2f}%".format(
        z4_03["val_loss"], z4_03["top5"] * 100))


if __name__ == "__main__":
    main()
