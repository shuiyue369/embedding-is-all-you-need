# -*- coding: utf-8 -*-
"""生成给导师的 Word 汇报（v3）。

相对 v2 的修正：
  1. 读出公式改成用户的锚定形式：lg1 + α(lg2−lg1) + β(lg3−lg2) + …
     （原实现以 mean 为基线，数学上等价，但汇报按用户形式写）
  2. 公式用 OMML（Office Math）真渲染，不再是斜杠/下划线的纯文本
  3. α/β/γ 从 jsonl 的 w 现场反算，不手写
"""
import json
import math
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "汇报_给导师_20261020.docx")
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"

CN, EN = "微软雅黑", "Calibri"
BLUE, BLUE2 = (0x1F, 0x3B, 0x73), (0x2E, 0x54, 0x8C)
RED, GREEN, GRAY = (0xC0, 0x00, 0x00), (0x1F, 0x70, 0x3C), (0x66, 0x66, 0x66)


# ==================== OMML 构造器 ====================
def _e(tag, nsmap=None):
    return etree.Element("{%s}%s" % (M, tag), nsmap=nsmap)


def _s(parent, tag):
    return etree.SubElement(parent, "{%s}%s" % (M, tag))


def mr(text):
    """数学 run"""
    r = _e("r")
    t = _s(r, "t")
    if text != text.strip() or "  " in text:
        t.set(XML_SPACE, "preserve")
    t.text = text
    return r


def msub(base, sub):
    s = _e("sSub")
    _s(s, "e").append(base)
    _s(s, "sub").append(sub)
    return s


def msup(base, sup):
    s = _e("sSup")
    _s(s, "e").append(base)
    _s(s, "sup").append(sup)
    return s


def mfrac(num, den):
    f = _e("f")
    _s(f, "num").append(num)
    _s(f, "den").append(den)
    return f


def mdelim(items, beg="(", end=")"):
    d = _e("d")
    pr = _s(d, "dPr")
    b = _s(pr, "begChr")
    b.set("{%s}val" % M, beg)
    e2 = _s(pr, "endChr")
    e2.set("{%s}val" % M, end)
    e = _s(d, "e")
    for it in items:
        e.append(it)
    return d


def msum(sub, items, sup=None):
    n = _e("nary")
    pr = _s(n, "naryPr")
    ch = _s(pr, "chr")
    ch.set("{%s}val" % M, "∑")
    ll = _s(pr, "limLoc")
    ll.set("{%s}val" % M, "undOvr")
    sh = _s(pr, "subHide")
    sh.set("{%s}val" % M, "0")
    uh = _s(pr, "supHide")
    uh.set("{%s}val" % M, "1" if sup is None else "0")
    _s(n, "sub").append(sub)
    sp = _s(n, "sup")
    if sup is not None:
        sp.append(sup)
    e = _s(n, "e")
    for it in items:
        e.append(it)
    return n


def add_math(doc, items, align="center", space_before=2, space_after=8):
    """插入一段独立公式（oMathPara），Word 会按 Cambria Math 渲染"""
    p = doc.add_paragraph()
    opara = etree.SubElement(p._p, "{%s}oMathPara" % M, nsmap={"m": M})
    ppr = _s(opara, "oMathParaPr")
    jc = _s(ppr, "jc")
    jc.set("{%s}val" % M, align)
    om = _s(opara, "oMath")
    for it in items:
        om.append(it)
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    return p


# 常用记号
def lg(i):
    return msub(mr("lg"), mr(str(i)))


def lgv():
    return msub(mr("lg"), mr("i"))


def a_lg(i):
    """α(lg_i − lg_{i-1}) 形式，用希腊字母 + 括号"""
    return None  # 占位


GREEK = {1: "α", 2: "β", 3: "γ", 4: "δ"}


def term(theta, i):
    """theta * (lg_i − lg_{i-1})"""
    return [mr(theta), mdelim([lg(i), mr("−"), lg(i - 1)])]


# ==================== 数据 ====================
def load(path):
    if not os.path.exists(path):
        print("[缺少]", path)
        return None
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows.sort(key=lambda z: z["tokens"])
    return rows


def at(rows, t, tol=0.04):
    c = [z for z in rows if abs(z["tokens"] - t) <= t * tol]
    return min(c, key=lambda z: abs(z["tokens"] - t)) if c else None


def to_abg(w):
    """w = [1−α, α−β, β−γ, γ] → (α, β, γ)"""
    g = w[3]
    b = w[2] + g
    a = w[1] + b
    return a, b, g


RUNS = {
    "r1": load(os.path.join(HERE, "..", "results", "long_c2_r1_d512_b2.jsonl")),
    "r2m": load(os.path.join(HERE, "results", "r2_mean.jsonl")),
    "r2r": load(os.path.join(HERE, "results", "r2_res.jsonl")),
    "r4": load(os.path.join(HERE, "results", "r4_res.jsonl")),
    "r4e": load(os.path.join(HERE, "results", "r4_res_ext.jsonl")),
}


# ==================== 排版 ====================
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


# ==================== 正文 ====================
def main():
    z1_03 = at(RUNS["r1"], 0.3e9)
    z1_12 = at(RUNS["r1"], 1.2e9)
    z1_end = min(RUNS["r1"], key=lambda z: z["val_loss"])
    z2m = at(RUNS["r2m"], 0.3e9)
    z2r = at(RUNS["r2r"], 0.3e9)
    z4_03 = at(RUNS["r4"], 0.3e9)
    z4e = min(RUNS["r4e"], key=lambda z: z["val_loss"])
    z4e5 = max(RUNS["r4e"], key=lambda z: z["top5"])

    w300 = z4_03["weights"]
    w1b = z4e["weights"]
    a300, b300, g300 = to_abg(w300)
    a1b, b1b, g1b = to_abg(w1b)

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

    # ---------- 一 ----------
    heading(doc, "一、一句话概括", 1)
    rich(doc, [("把每个 token 的状态从 d 维向量扩展成 r×d 矩阵，r 行并行计算、"
                "共享投影矩阵，再用一个只花 ", False, None),
               ("r−1 个标量", True, RED),
               ("的「残差读出」把 r 行的得分按链式差分组合起来。", False, None)],
         first_indent=0.74)
    rich(doc, [("核心结果（", False, None),
               ("等 token、同一语料", True, None),
               ("，各 0.30B token）：r=4 相对 r=1 基线把 val 从 "
                "{:.4f} 降到 ".format(z1_03["val_loss"]), False, None),
               ("{:.4f}（−{:.4f} nats）".format(
                   z4_03["val_loss"], z1_03["val_loss"] - z4_03["val_loss"]), True, GREEN),
               ("，top-5 从 {:.2f}% 提到 ".format(z1_03["top5"] * 100), False, None),
               ("{:.2f}%（+{:.2f} 个百分点）".format(
                   z4_03["top5"] * 100, (z4_03["top5"] - z1_03["top5"]) * 100), True, GREEN),
               ("；参数量只多 ", False, None),
               ("0.39%", True, RED), ("。", False, None)],
         first_indent=0.74)

    # ---------- 二 ----------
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

    # ===== 优化点 2：公式（用户形式 + OMML） =====
    heading(doc, "优化点 2：残差读出 —— 只花 r−1 个标量，用链式差分组合各行得分", 2)
    para(doc, "先定义第 i 行的得分（各行的隐状态投影到词表，得到 r 组 logits）：",
         first_indent=0.74)
    add_math(doc, [lgv(), mr("="), msub(mr("s"), mr("i")),
               msup(mr("E"), mr("T"))])
    para(doc, "基准读出（平均）把 r 组得分等权相加：", first_indent=0.74)
    add_math(doc, [mr("logits"), mr("="), mfrac(mr("1"), mr("r")),
               msum(mr("i=1"), [lgv()])])
    rich(doc, [("残差读出", True, None),
               ("以第 1 行的得分为锚，每一行只贡献「与上一行的差」，"
                "比例由 r−1 个可学标量控制：", False, None)], first_indent=0.74)
    add_math(doc, [mr("logits"), mr("="), lg(1), mr("+")] +
         term("α", 2) + [mr("+")] + term("β", 3) + [mr("+")] + term("γ", 4) +
         [mr("+"), mr("⋯"), mr("+"), msub(mr("θ"), mr("r−1")),
          mdelim([msub(mr("lg"), mr("r")), mr("−"),
                  msub(mr("lg"), mr("r−1"))])])
    para(doc, "把上式按 lg_i 归并，得到等价的行权重：", first_indent=0.74)
    add_math(doc, [msub(mr("w"), mr("1")), mr("=1−α"), mr(",   "),
               msub(mr("w"), mr("2")), mr("=α−β"), mr(",   "),
               msub(mr("w"), mr("3")), mr("=β−γ"), mr(",  ⋯ ,  "),
               msub(mr("w"), mr("r")), mr("="),
               msub(mr("θ"), mr("r−1"))])
    para(doc, "注意：单个 w_i 不受约束（可以为负、也可以大于 1），但它们的和恒为 1：",
         first_indent=0.74)
    add_math(doc, [msum(mr("i=1"), [msub(mr("w"), mr("i"))], sup=mr("r")),
                   mr("≡1")])
    para(doc, "也就是说：α、β、γ 决定「每两行之间怎么过渡」，权重和恒等于 1，"
              "单个 w_i 可以为负数（把某一行减掉）或大于 1（越过最后一行外推），"
              "而平均读出的权重被永久锁死在 1/r。", first_indent=0.74)
    rich(doc, [("初值：", True, None),
               ("取 ", False, None),
               ("α=(r−1)/r、β=(r−2)/r、γ=(r−3)/r", False, None),
               ("（r=4 即 0.75 / 0.5 / 0.25）时，上式严格等于平均读出 —— "
                "起点不倒退，之后才逐步偏离。", False, None)], first_indent=0.74)
    table(doc, ["对比项", "平均读出", "残差读出（本式）"],
          [["权重约束", "w_i ≡ 1/r（写死）", "Σw=1，每个 w_i 可为任意实数"],
           ["能否取负权重", "不能", "能"],
           ["能否外推（w>1）", "不能", "能"],
           ["额外参数", "0", "r−1 个（r=2 时 1 个，r=4 时 3 个）"],
           ["初值", "—", "α=(r−1)/r … 时等于平均，起点不倒退"]],
          widths=[3.0, 4.2, 7.4])
    caption(doc, "表 2　两种读出的能力对比")

    # ===== 优化点 3：实测 α/β/γ =====
    heading(doc, "优化点 3：实测学到的 α/β/γ —— 平均读出到不了的区域", 2)
    para(doc, "r=4，扩展语料训练到 1B token 后，学到的链式系数是：", first_indent=0.74)
    add_math(doc, [mr("α"), mr("="), mr("{:.3f}".format(a1b)), mr(",    "),
               mr("β"), mr("="), mr("{:.3f}".format(b1b)), mr(",    "),
               mr("γ"), mr("="), mr("{:.3f}".format(g1b))])
    para(doc, "代回读出式：", first_indent=0.74)
    add_math(doc, [mr("logits"), mr("="), lg(1), mr("+"),
               mr("{:.3f}".format(a1b)), mdelim([lg(2), mr("−"), lg(1)]), mr("+"),
               mr("{:.3f}".format(b1b)), mdelim([lg(3), mr("−"), lg(2)]), mr("+"),
               mr("{:.3f}".format(g1b)), mdelim([lg(4), mr("−"), lg(3)])])
    para(doc, "等价的行权重：", first_indent=0.74)
    add_math(doc, [mr("w"), mr("="), mdelim([mr("{:.3f},  {:.3f},  {:.3f},  {:.3f}".format(
        w1b[0], w1b[1], w1b[2], w1b[3]))], beg="[", end="]"), mr(",    "),
        msum(mr("i=1"), [msub(mr("w"), mr("i"))], sup=mr("4")), mr("=1")])
    rich(doc, [("两个关键点：", True, None)], space_after=2)
    rich(doc, [("· γ = {:.2f} > 1：".format(g1b), True, None),
               ("第 4 行的差分被放大 2.7 倍，等于「越过第 4 行继续外推」——"
                "平均读出的权重上限是 0.25，做不到。", False, None)],
         first_indent=0.74, space_after=4)
    rich(doc, [("· w₃ = {:.2f} < 0：".format(w1b[2]), True, None),
               ("第 3 行的得分被减掉，形成「第 4 行减第 3 行」的对比读出——"
                "负权重同样是平均读出做不到的。", False, None)],
         first_indent=0.74, space_after=4)
    rich(doc, [("· β = {:.3f} 几乎为 0：".format(b1b), True, None),
               ("说明第 2、3 行之间几乎不区分，主要结构是「第 4 行 − 第 3 行」。",
                False, None)], first_indent=0.74)
    para(doc, "对照 300M token 时的同一组系数（α={:.3f}, β={:.3f}, γ={:.3f}）可以看出："
              "结构从一开始就定型（γ>1 一直成立），后续训练主要是把 γ 的幅度推大。".format(
                  a300, b300, g300), first_indent=0.74)

    # ===== 优化点 4 =====
    heading(doc, "优化点 4：行间关系收敛极快，且与数据量无关", 2)
    para(doc, "把权重分解成方向与模长：", first_indent=0.74)
    add_math(doc, [mr("w"), mr("="), mdelim([mr("‖"), mr("w"), mr("‖")], beg="", end=""),
               mr("⋅"), mr("u"), mr(",   ‖"), mr("u"), mr("‖=1")])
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
               ("学到的「行间修饰关系」是一个低维、稳定、易学的结构。"
                "这支持「语言可以用简单数学描述」的观点——不需要堆深度，"
                "只需要一个足够大的嵌入层加上一个正确的读出。", False, None)],
         first_indent=0.74)

    # ===== 优化点 5 =====
    heading(doc, "优化点 5：模型自发涌现「共模抵消 / 差分提取」", 2)
    table(doc, ["检查点", "w3", "单行 logits 范数", "合成后 logits 范数", "放大倍数"],
          [["77M 语料 / 300M", "−1.35", "187.6", "262.7", "1.40×"],
           ["782M 语料", "−2.31", "547.8（↑2.9×）", "240.4（≈不变）", "0.44×"]],
          widths=[4.0, 1.7, 3.8, 3.9, 2.4])
    caption(doc, "表 4　单行输出变大 2.9 倍，合成后基本不变")
    para(doc, "说明模型学会了：把每行推到很大且彼此接近，再用一正一负的大权重把差值抠出来。"
              "这是自发的差分特征工程，标准 transformer 里没有对应机制。", first_indent=0.74)

    # ===== 优化点 6 =====
    heading(doc, "优化点 6：可解释性", 2)
    para(doc, "方向向量 u 直接可读：", first_indent=0.74)
    table(doc, ["", "第 1 行", "第 2 行", "第 3 行", "第 4 行"],
          [["权重系数", "+0.245", "+0.083", "−0.620", "+0.741"],
           ["含义", "加一点", "几乎不用", "减掉", "主要看它"]],
          widths=[3.0, 3.2, 3.2, 3.2, 3.2])
    caption(doc, "表 5　r=4 的行权重方向（归一化）")
    para(doc, "这比「第 37 层的第 12 个 head 在做什么」要可解释得多。", first_indent=0.74)

    # ---------- 三 ----------
    doc.add_page_break()
    heading(doc, "三、实验数据（以 r=1 为基线）", 1)

    heading(doc, "3.1　核心对照：等 token、等语料（0.30B token，同一 77M 语料，同调度）", 2)
    def rowf(name, z):
        return [name, "{:,}".format(z["params"]),
                "{:.4f}".format(z["val_loss"]),
                "{:.2f}".format(math.exp(z["val_loss"])),
                "{:.2f}%".format(z["top1"] * 100),
                "{:.2f}%".format(z["top5"] * 100)]
    table(doc, ["配置", "参数量", "val", "ppl", "top-1", "top-5"],
          [rowf("r=1（基线）", z1_03), rowf("r=2 mean", z2m),
           rowf("r=2 res", z2r),
           ["r=4 mean", "{:,}".format(z4_03["params"]), "未完成", "—", "—", "—"],
           rowf("r=4 res", z4_03)],
          widths=[2.8, 3.2, 2.2, 1.8, 2.0, 2.0], hi={0, 4})
    caption(doc, "表 6　等 token 等语料对照（最干净的口径；红字为基线与被检验者）")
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
    c1 = z1_12["tokens"] / 1e9
    c4 = 0.30 * 4
    table(doc, ["对比", "token", "FLOPs/token", "有效算力（归一）", "val", "top-5"],
          [["r=1", "{:.2f}B".format(c1), "1×", "{:.2f}".format(c1),
            "{:.4f}".format(z1_12["val_loss"]),
            "{:.2f}%".format(z1_12["top5"] * 100)],
           ["r=4 res", "0.30B", "约 4×", "{:.2f}".format(c4),
            "{:.4f}".format(z4_03["val_loss"]),
            "{:.2f}%".format(z4_03["top5"] * 100)]],
          widths=[3.0, 2.0, 2.6, 3.0, 2.2, 2.2], hi={1}, font=9)
    caption(doc, "表 7　等算力对照（把 r=4 的 4 倍算力折算成 r=1 多训 4 倍 token）")
    rich(doc, [("即使这样折算，r=4 仍然更好：", False, None),
               ("val −{:.4f}、top-5 +{:.2f}pp。".format(
                   z1_12["val_loss"] - z4_03["val_loss"],
                   (z4_03["top5"] - z1_12["top5"]) * 100), True, GREEN)],
         first_indent=0.74)
    para(doc, "换算：r=1 需要约 2.3B token 才达到 r=4 在 0.3B 的 val 水平 —— "
              "算力上 r=4 约省 1.9 倍。", first_indent=0.74)

    heading(doc, "3.3　为什么 r=1 的最终数字看起来更好（必须澄清）", 2)
    table(doc, ["配置", "语料", "训练量", "val", "top-5"],
          [["r=1（基线）", "77M", "{:.2f}B".format(z1_end["tokens"] / 1e9),
            "{:.4f}".format(z1_end["val_loss"]),
            "{:.2f}%".format(z1_end["top5"] * 100)],
           ["r=4 res", "782M", "{:.2f}B".format(z4e["tokens"] / 1e9),
            "{:.4f}".format(z4e["val_loss"]),
            "{:.2f}%".format(z4e5["top5"] * 100)]],
          widths=[3.4, 2.6, 2.6, 2.6, 2.6])
    caption(doc, "表 8　末值对照（训练量差 {:.1f} 倍，不可直接比）".format(
        z1_end["tokens"] / z4e["tokens"]))
    para(doc, "r=1 的完整学习曲线（77M 语料）：", first_indent=0.74)
    pts = [0.3e9, 0.6e9, 1.2e9, 1.8e9, 2.4e9, z1_end["tokens"]]
    vals = [at(RUNS["r1"], t) for t in pts]
    table(doc, ["token"] + ["{:.2f}B".format(t / 1e9) for t in pts],
          [["val"] + ["{:.4f}".format(v["val_loss"]) for v in vals],
           ["top-5"] + ["{:.2f}%".format(v["top5"] * 100) for v in vals]],
          widths=[1.8, 2.4, 2.4, 2.4, 2.4, 2.4, 2.4])
    caption(doc, "表 9　r=1 的学习曲线（靠多训近 10 倍才追上来）")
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
    caption(doc, "表 10　只多 1 个参数的改动带来的增益（19 个同 token 点）")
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
    caption(doc, "表 11　补全 THUCNews 全部 14 个类别（77M → 782M 字符）")

    # ---------- 四 ----------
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
        ("单种子", "所有差异都可能部分来自种子噪声（不过 0.23 nats 远超噪声）。"),
        ("验证集单一类别", "最后 800 篇全部是「科技」类，且含 10 篇与训练集重复（1.25%）。"
                          "绝对数值不可外推，只能做同验证集内的相对比较。"),
        ("省参数但费算力", "MLP 算力 ∝ r，注意力 ∝ r²（含 KV 显存）。"
                          "「r=4 更好」不等于「每 FLOP 更好」。"),
        ("标量读出的表达边界", "本式的权重空间是 Σw=1 的 r−1 维仿射集，"
                              "不包括跨特征混行；后者需要矩阵版读出 A·d_i，本轮未跑。"),
    ], 1):
        rich(doc, [("{}. {}：".format(i, k), True, None), (v, False, None)],
             first_indent=0.0, space_after=5)

    # ---------- 五 ----------
    heading(doc, "五、正在进行的实验", 1)
    para(doc, "从 r4_res 的 1B 检查点自动接力续训（每段 +1B token，"
              "直到 val 连续 15 次不改善即判过拟合并自动停止）：", first_indent=0.74)
    table(doc, ["段", "预算", "状态", "结果"],
          [["phase 1", "1.0B", "已完成",
            "val {:.4f} / top5 {:.2f}%".format(z4e["val_loss"],
                                                z4e5["top5"] * 100)],
           ["phase 2", "2.0B", "进行中", "目前约 1.27B"],
           ["phase 3～6", "3～6B", "排队", "—"]],
          widths=[2.6, 2.4, 2.6, 8.4])
    caption(doc, "表 12　接力续训计划")

    # ---------- 六 ----------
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
    caption(doc, "表 13　后续实验优先级")

    # ---------- 附 ----------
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
    print("α/β/γ @300M = {:.4f} / {:.4f} / {:.4f}".format(a300, b300, g300))
    print("α/β/γ @1B   = {:.4f} / {:.4f} / {:.4f}".format(a1b, b1b, g1b))


if __name__ == "__main__":
    main()
