# -*- coding: utf-8 -*-
"""生成给导师的 Word 汇报文档（python-docx）。

要点：
  · 中文字体必须显式设置 w:eastAsia，否则 Word 里中文会退化成默认字体
  · 表格用 'Table Grid' 样式并设置列宽，避免超出版心
  · 公式用 Unicode 文本表达（不依赖 LaTeX/OMML），保证任何 Word 都能显示
"""
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "汇报_给导师_20261020.docx")

CN = "微软雅黑"
EN = "Calibri"


def set_font(run, size=None, bold=None, color=None, cn=CN, en=EN):
    run.font.name = en
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), cn)
    rfonts.set(qn("w:ascii"), en)
    rfonts.set(qn("w:hAnsi"), en)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if color is not None:
        run.font.color.rgb = RGBColor(*color)


def para(doc, text, size=10.5, bold=False, color=None, align=None,
         space_after=6, first_indent=None, style=None):
    p = doc.add_paragraph(style=style)
    r = p.add_run(text)
    set_font(r, size=size, bold=bold, color=color)
    if align is not None:
        p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.25
    if first_indent is not None:
        p.paragraph_format.first_line_indent = Cm(first_indent)
    return p


def rich(doc, parts, size=10.5, space_after=6, first_indent=None):
    """parts: list of (text, bold, color)"""
    p = doc.add_paragraph()
    for t, b, c in parts:
        r = p.add_run(t)
        set_font(r, size=size, bold=b, color=c)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.25
    if first_indent is not None:
        p.paragraph_format.first_line_indent = Cm(first_indent)
    return p


def heading(doc, text, level=1):
    h = doc.add_heading(level=level)
    r = h.add_run(text)
    set_font(r, size={1: 15, 2: 12.5, 3: 11}[level], bold=True,
             color=(0x1F, 0x3B, 0x73) if level == 1 else (0x2E, 0x54, 0x8C))
    h.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    h.paragraph_format.space_after = Pt(6)
    return h


def table(doc, header, rows, widths=None, font=9.5, header_bg="1F3B73"):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = t.rows[0].cells
    for i, h in enumerate(header):
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        set_font(r, size=font, bold=True, color=(0xFF, 0xFF, 0xFF))
        tcPr = hdr[i]._tc.get_or_add_tcPr()
        shd = tcPr.makeelement(qn("w:shd"), {})
        shd.set(qn("w:fill"), header_bg)
        tcPr.append(shd)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            p = cells[i].paragraphs[0]
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if i == 0
                           else WD_ALIGN_PARAGRAPH.CENTER)
            r = p.add_run(str(v))
            set_font(r, size=font)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Cm(w)
    return t


def caption(doc, text):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_font(r, size=9, color=(0x66, 0x66, 0x66))
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)


def main():
    doc = Document()
    # A4 纸型 + 版心（content width = 21.0 - 2.3*2 = 16.4 cm）
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.3)
    sec.top_margin = sec.bottom_margin = Cm(2.2)
    content_w = 16.4

    # 标题
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("r×d 语义维度 + 残差读出：实验数据与架构优化点")
    set_font(r, size=19, bold=True, color=(0x1F, 0x3B, 0x73))
    p.paragraph_format.space_after = Pt(4)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("2026-10-20　|　单机 RTX 500 Ada Laptop (4 GB)　|　"
                  "字符级 THUCNews　|　L=128　|　bf16 + TF32 + 梯度累积")
    set_font(r, size=9, color=(0x70, 0x70, 0x70))
    p.paragraph_format.space_after = Pt(14)

    # ---------------- 一、概括 ----------------
    heading(doc, "一、一句话概括", 1)
    rich(doc, [
        ("把每个 token 的状态从 d 维向量扩展成 r×d 矩阵，r 行并行计算、共享投影矩阵，"
         "再用一个只花 ", False, None),
        ("r−1 个标量", True, (0xC0, 0x00, 0x00)),
        ("的「残差读出」把 r 行的得分组合起来。参数只增加 ", False, None),
        ("0.28%", True, (0xC0, 0x00, 0x00)),
        ("（r=2→4），却让模型能表达「哪一行重要、哪一行要减掉」这种"
         "标准平均读出在数学上无法表达的结构。", False, None),
    ], first_indent=0.74)

    # ---------------- 二、优化点 ----------------
    heading(doc, "二、架构优化点（重点）", 1)

    heading(doc, "优化点 1：参数效率 —— 用 0.28% 的参数换 r 倍宽度", 2)
    table(doc,
          ["方案", "参数量", "相对 r=2"],
          [["r=2, d=512", "8,356,352", "—"],
           ["r=4, d=512", "8,379,904", "+0.28%"],
           ["对照：d 256 → 512", "17,794,048", "+258%"]],
          widths=[6.0, 4.6, 3.4])
    caption(doc, "表 1　参数量对比（词表 4002，2 个 block）")
    para(doc, "Q/K/V/O 投影矩阵与 MLP 的 fc1/fc2 全部 r 行共享（仍是 d×d），"
              "r 只增加逐行偏置 3rd、逐行 norm 增益 3rd、行混合矩阵 r²d、行嵌入 rd。",
         first_indent=0.74)
    rich(doc, [("代价转移到算力：MLP 每行各算一遍 → 算力 ∝ r。"
                "所以这个架构定位是", False, None),
               ("「省参数、费算力」", True, None),
               ("，适合参数是瓶颈、算力不是瓶颈的场景。", False, None)],
         first_indent=0.74)

    heading(doc, "优化点 2：残差读出 —— 用 r−1 个标量解锁整个仿射权重空间", 2)
    para(doc, "读出在得分空间做（lg_i = s_i · Eᵀ），两种读出分别是：", first_indent=0.74)
    rich(doc, [("　　mean:　logits = (1/r) Σ_i lg_i", False, (0x33, 0x33, 0x33))],
         space_after=2)
    rich(doc, [("　　res: 　logits = (1/r) Σ_i lg_i + Σ_{i=1..r-1} t_i (lg_{i+1} − lg_i)",
                False, (0x33, 0x33, 0x33))], space_after=6)
    para(doc, "等价于加权和 logits = Σ_i w_i lg_i，其中 w_i = 1/r + t_{i−1} − t_i，"
              "且 Σw ≡ 1 恒成立。", first_indent=0.74)
    table(doc,
          ["对比项", "mean 读出", "残差读出"],
          [["权重约束", "w_i ≡ 1/r（写死）", "Σw=1，每个 w_i 可为任意实数"],
           ["能否取负权重", "不能", "能"],
           ["能否外推（w>1）", "不能", "能"],
           ["额外参数", "0", "r−1 个（r=2 时 1 个，r=4 时 3 个）"],
           ["初值", "—", "t=0 时严格等于 mean，起点不倒退"]],
          widths=[3.0, 4.2, 7.2])
    caption(doc, "表 2　两种读出的能力对比")

    heading(doc, "优化点 3：实测模型真的走进了 mean 架构到不了的区域", 2)
    para(doc, "训练后学到的有效行权重（r=4，扩展语料 1B token）：", first_indent=0.74)
    rich(doc, [("　　w = [ +0.681,  +0.246,  −2.602,  +2.676 ]", True,
                (0xC0, 0x00, 0x00))], space_after=6)
    para(doc, "换算成「锚定在第 1 个得分」的链式写法：", first_indent=0.74)
    rich(doc, [("　　out = lg1 + 0.408 (lg2−lg1) + 0.341 (lg3−lg2) + 2.523 (lg4−lg3)",
                False, (0x33, 0x33, 0x33))], space_after=6)
    rich(doc, [("· w3 = −2.60 < 0：", True, None),
               ("第 3 行的得分被减掉（对比读出）", False, None)], space_after=2)
    rich(doc, [("· γ = 2.52 > 1：", True, None),
               ("越过第 4 行继续外推", False, None)], space_after=2)
    rich(doc, [("· mean 读出的权重永远只能是 +0.25，这两点它都做不到。", False,
                (0xC0, 0x00, 0x00))], space_after=6)

    heading(doc, "优化点 4：行间关系收敛极快，且与数据量无关", 2)
    para(doc, "把权重分解成方向与模长：w = ‖w‖ · u", first_indent=0.74)
    table(doc,
          ["配置", "后 20% 段角速度", "‖w‖", "方向 u"],
          [["r2_res", "—", "0.72", "[+0.548, +0.836]"],
           ["r4_res（77M 语料 / 300M token）", "0.379° / 千步", "2.166",
            "[+0.329, +0.052, −0.625, +0.706]"],
           ["r4_res_ext（782M 语料 / 1B token）", "0.197° / 千步", "2.229",
            "[+0.245, +0.083, −0.620, +0.741]"]],
          widths=[5.6, 3.0, 1.6, 6.0], font=8.5)
    caption(doc, "表 3　gate 的方向与模长（末段低至 0.003°）")
    rich(doc, [("两个关键事实：① 方向收敛（角速度 < 0.4°/千步）；② ", False, None),
               ("方向与数据量几乎无关", True, (0xC0, 0x00, 0x00)),
               ("——语料扩大 10 倍、训练量 3.3 倍，两个方向只差约 8°。", False, None)],
         first_indent=0.74)
    rich(doc, [("推论：", True, None),
               ("残差读出学到的「行间修饰关系」是一个低维、稳定、易学的结构。"
                "这支持「语言可以用简单数学描述」的观点——它不需要堆深度，"
                "只需要一个足够大的嵌入层加上一个正确的读出。", False, None)],
         first_indent=0.74)

    heading(doc, "优化点 5：模型自发涌现「共模抵消 / 差分提取」", 2)
    table(doc,
          ["检查点", "w3", "单行 logits 范数", "合成后 logits 范数", "放大倍数"],
          [["77M 语料 / 300M", "−1.35", "187.6", "262.7", "1.40×"],
           ["782M 语料", "−2.31", "547.8（↑2.9×）", "240.4（≈不变）", "0.44×"]],
          widths=[4.0, 1.7, 3.8, 3.9, 2.4])
    caption(doc, "表 4　单行输出变大 2.9 倍，合成后基本不变")
    para(doc, "说明模型学会了：把每行推到很大且彼此接近，再用一正一负的大权重把差值抠出来。"
              "这是自发的差分特征工程，标准 transformer 里没有对应机制。", first_indent=0.74)

    heading(doc, "优化点 6：可解释性", 2)
    para(doc, "读出权重直接可读：", first_indent=0.74)
    rich(doc, [("　　u = [ +0.245,  +0.083,  −0.620,  +0.741 ]", True,
                (0x33, 0x33, 0x33))], space_after=2)
    rich(doc, [("　　　　　 第1行　　 第2行　　 第3行　　 第4行", False,
                (0x80, 0x80, 0x80))], space_after=2)
    rich(doc, [("　　　　　 加一点　 几乎不用　  减掉　  主要看它", False,
                (0x80, 0x80, 0x80))], space_after=6)
    para(doc, "这比「第 37 层的第 12 个 head 在做什么」要可解释得多。", first_indent=0.74)

    # ---------------- 三、数据 ----------------
    doc.add_page_break()
    heading(doc, "三、实验数据", 1)

    heading(doc, "3.1　四个配置的最优指标（验证集全程相同）", 2)
    table(doc,
          ["配置", "参数量", "训练量", "val", "ppl", "top-1", "top-5"],
          [["r2_mean", "8,356,352", "0.30B", "3.5565", "35.04", "35.39%", "55.82%"],
           ["r2_res", "8,356,353（+1）", "0.30B", "3.5551", "34.99", "35.35%", "55.96%"],
           ["r4_res", "8,379,907", "0.30B", "3.5240", "33.92", "35.89%", "56.26%"],
           ["r4_res_ext", "8,379,907", "1.00B", "3.4772", "32.37", "36.06%", "56.87%"]],
          widths=[3.2, 3.4, 1.8, 1.8, 1.6, 1.8, 1.8], font=9)
    caption(doc, "表 5　全部配置的最优验证指标")

    heading(doc, "3.2　同 token 位置对照（300M，三者同语料同调度）", 2)
    table(doc,
          ["配置", "val", "top-5", "有效行权重 w"],
          [["r2_mean", "3.5565", "55.82%", "[0.500, 0.500]"],
           ["r2_res", "3.5551", "55.96%", "[0.396, 0.604]"],
           ["r4_res", "3.5240", "56.25%", "[0.713, 0.112, −1.354, 1.529]"]],
          widths=[3.2, 2.2, 2.2, 8.8])
    caption(doc, "表 6　同位置对照（r=4 的负权重已经出现）")

    heading(doc, "3.3　r=2 的配对对照（19 个同 token 点）", 2)
    table(doc,
          ["指标", "Δ(res − mean)", "胜率"],
          [["val loss", "−0.0026", "（噪声内）"],
           ["top-5", "+0.139 pp", "17 / 19"]],
          widths=[3.6, 5.0, 4.0])
    caption(doc, "表 7　残差读出的纯增益（r=2）")
    para(doc, "top-5 的方向一致性很强（17/19）；val 的 −0.0026 低于单点分辨率"
              "（评估集 1.22M token，标准误约 0.0055）。", first_indent=0.74)

    heading(doc, "3.4　扩展语料的效果（同一模型，只换数据量）", 2)
    table(doc,
          ["", "77M 语料 / 300M token", "782M 语料 / 1B token", "Δ"],
          [["val", "3.5240", "3.4772", "−0.0468（8.5 个标准误）"],
           ["ppl", "33.92", "32.37", "−1.55"],
           ["top-5", "56.26%", "56.87%", "+0.61 pp"]],
          widths=[2.0, 4.4, 4.4, 5.2])
    caption(doc, "表 8　扩语料的收益（补全 THUCNews 全部 14 个类别）")

    # ---------------- 四、局限 ----------------
    heading(doc, "四、必须说明的局限", 1)
    limits = [
        ("缺一个关键对照", "r4_mean（r=4 + 平均读出）只跑到 step 1000。没有它，"
         "无法回答「r=4 的收益里有多少来自残差读出、多少来自 4 行本身的算力」。"
         "r=2 上 res vs mean 的效应很小（+0.14pp top-5），r=4 上是否放大——尚未测量。"),
        ("单种子", "所有差异都可能部分来自种子噪声。"),
        ("验证集单一类别", "最后 800 篇全部是「科技」类，且含 10 篇与训练集重复（1.25%）。"
         "绝对数值不可外推，只能做同验证集内的相对比较。"),
        ("实际语料比想象的小", "原 4 类只有 77.4M 字符（300M token = 3.87 遍）。"
         "现已补全到 782M 字符（14 类全量，约 2.1 GB）。"),
        ("省参数但费算力", "MLP 算力 ∝ r，注意力 ∝ r²（含 KV 显存）。"
         "「r=4 更好」不等于「每 FLOP 更好」。"),
        ("标量 gate 的等价性", "Σ w_i lg_i ≡ (Σ w_i s_i) Eᵀ，所以这一版在状态空间实现也等价。"
         "真正超出现有表达力的是矩阵版读出（跨特征混行），本轮未跑。"),
    ]
    for i, (k, v) in enumerate(limits, 1):
        rich(doc, [("{}. {}：".format(i, k), True, None), (v, False, None)],
             first_indent=0.0, space_after=5)

    # ---------------- 五、进行中 ----------------
    heading(doc, "五、正在进行的实验", 1)
    para(doc, "从 r4_res 的 1B 检查点自动接力续训（每段 +1B token 预算，"
              "直到 val 连续 15 次不改善即判过拟合、自动停止）：", first_indent=0.74)
    table(doc,
          ["段", "预算", "状态", "结果"],
          [["phase 1", "1.0B", "已完成", "val 3.4772 / top5 56.87%"],
           ["phase 2", "2.0B", "进行中", "目前 1.25B，val 3.6096"],
           ["phase 3～6", "3～6B", "排队", "—"]],
          widths=[2.6, 2.4, 2.6, 8.4])
    caption(doc, "表 9　接力续训计划")
    para(doc, "这会给出「这个架构在这个数据上的容量上限」一个直接答案。", first_indent=0.74)

    # ---------------- 六、下一步 ----------------
    heading(doc, "六、下一步建议（按性价比排序）", 1)
    table(doc,
          ["优先级", "实验", "耗时", "能回答什么"],
          [["1", "r4_mean（扩展语料，1B）", "约 17h", "残差读出的纯增益（唯一缺失的对照）"],
           ["2", "r2_mean / r2_res（扩展语料）", "各约 10h", "小 r 上同样的对照是否成立"],
           ["3", "矩阵版读出（A·d_i，跨特征混行）", "待定", "唯一真正超出现有表达力的版本"],
           ["4", "多种子复跑", "3×", "把 +0.14pp 这类小效应钉死"]],
          widths=[1.5, 6.1, 2.2, 6.4], font=9)
    caption(doc, "表 10　后续实验优先级")

    # ---------------- 附 ----------------
    heading(doc, "附：复现方式", 1)
    for line in [
        "代码：10.16/spec/残差读出/resread.py（模型 + 训练，自包含）",
        "门控分析：10.16/spec/残差读出/gate_analysis.py（方向 / 模长分解）",
        "尺度诊断：10.16/spec/残差读出/diag_scale.py（logits 幅度）",
        "结果：10.16/spec/残差读出/results/*.jsonl（逐评估点，含每点的 w）",
        "检查点：10.16/spec/残差读出/ckpt/*.pt（每 1000 步覆盖保存）",
    ]:
        p = doc.add_paragraph()
        r = p.add_run(line)
        set_font(r, size=9.5, cn="Consolas", en="Consolas")
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.15

    doc.save(OUT)
    print("已保存:", OUT)
    print("大小: {:.1f} KB".format(os.path.getsize(OUT) / 1024))


if __name__ == "__main__":
    main()
