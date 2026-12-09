# -*- coding: utf-8 -*-
"""生成「矩阵语义模型」汇报 PPT。"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from lxml import etree

HERE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE_DIR, "矩阵语义模型_汇报.pptx")

NAVY = RGBColor(0x12, 0x32, 0x5C)
BLUE = RGBColor(0x2F, 0x5A, 0xA8)
LBLUE = RGBColor(0xDF, 0xEA, 0xFF)
GRAY = RGBColor(0x55, 0x55, 0x55)
LGRAY = RGBColor(0xF2, 0xF4, 0xF7)
RED = RGBColor(0xB8, 0x3A, 0x3A)
LRED = RGBColor(0xFF, 0xE6, 0xE6)
GREEN = RGBColor(0x2F, 0x7A, 0x2F)
LGREEN = RGBColor(0xE6, 0xF2, 0xE6)
ORANGE = RGBColor(0xC9, 0x8A, 0x1A)
LORANGE = RGBColor(0xFF, 0xF2, 0xDD)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Microsoft YaHei"

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def set_font(run, size=18, bold=False, color=NAVY, italic=False):
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color
    f.name = FONT
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find('{http://schemas.openxmlformats.org/drawingml/2006/main}ea')
    if ea is None:
        ea = etree.SubElement(rPr, '{http://schemas.openxmlformats.org/drawingml/2006/main}ea')
    ea.set('typeface', FONT)


def textbox(slide, x, y, w, h, lines, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    """lines: list of (text, size, bold, color, space_after) 或 str"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    first = True
    for ln in lines:
        if isinstance(ln, str):
            ln = (ln, 18, False, NAVY, 6)
        txt, size, bold, color, sa = ln
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = align
        p.space_after = Pt(sa)
        r = p.add_run()
        r.text = txt
        set_font(r, size, bold, color)
    return tb


def title_bar(slide, title, sub=""):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.12))
    bar.fill.solid(); bar.fill.fore_color.rgb = BLUE; bar.line.fill.background()
    textbox(slide, 0.65, 0.32, 12.0, 0.7, [(title, 28, True, NAVY, 0)])
    if sub:
        textbox(slide, 0.65, 1.02, 12.0, 0.42, [(sub, 13, False, GRAY, 0)])
    ln = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.65), Inches(1.46), Inches(12.0), Inches(0.02))
    ln.fill.solid(); ln.fill.fore_color.rgb = RGBColor(0xD0, 0xD7, 0xE2); ln.line.fill.background()


def card(slide, x, y, w, h, head, body, fc=LGRAY, ec=BLUE, hs=15, bs=13):
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.solid(); box.fill.fore_color.rgb = fc
    box.line.color.rgb = ec; box.line.width = Pt(1.2)
    box.shadow.inherit = False
    box.adjustments[0] = 0.06
    textbox(slide, x + 0.22, y + 0.16, w - 0.44, 0.35, [(head, hs, True, ec if ec != BLUE else NAVY, 0)])
    textbox(slide, x + 0.22, y + 0.62, w - 0.44, h - 0.8,
            [(b, bs, False, NAVY, 6) for b in body])


def table(slide, x, y, w, rows, col_w=None, fs=13, header_fill=BLUE, row_h=0.36):
    nr, nc = len(rows), len(rows[0])
    h = Inches(row_h * nr)
    gt = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), h).table
    if col_w:
        tot = sum(col_w)
        for i, cw in enumerate(col_w):
            gt.columns[i].width = Emu(int(Inches(w) * cw / tot))
    for i, row in enumerate(rows):
        gt.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = gt.cell(i, j)
            cell.text = str(val)
            cell.margin_left = Inches(0.08); cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.02); cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if i == 0 else (WHITE if i % 2 else LGRAY)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
            for r in p.runs:
                set_font(r, fs, i == 0, WHITE if i == 0 else NAVY)
    return gt


def note(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def new(title, sub=""):
    s = prs.slides.add_slide(BLANK)
    if title:
        title_bar(s, title, sub)
    return s


# ---------------------------------------------------------------- 1 封面
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(2.55), Inches(0.09), Inches(1.9))
bar.fill.solid(); bar.fill.fore_color.rgb = RGBColor(0x4A, 0x9E, 0xFF); bar.line.fill.background()
textbox(s, 1.25, 2.45, 11.0, 1.0, [("从词向量到词矩阵", 42, True, WHITE, 0)])
textbox(s, 1.25, 3.35, 11.0, 1.0, [("为 Transformer 引入行维度的语义空间", 26, False, RGBColor(0xC9, 0xDB, 0xFF), 0)])
textbox(s, 1.25, 4.62, 11.0, 0.5, [("r × d 语义矩阵 · 多维注意力 · 残差读出", 16, False, RGBColor(0x9F, 0xB6, 0xDA), 0)])
textbox(s, 1.25, 6.35, 8.0, 0.5, [("汇报人：___　　导师：___　　2026-11-09", 14, False, RGBColor(0x9F, 0xB6, 0xDA), 0)])
note(s, "各位老师、同学好。今天汇报的题目是《从词向量到词矩阵》——我们尝试把 Transformer 里"
        "每个 token 的 1×d 词向量，扩展成 r×d 的语义矩阵，看看多出来的行维度能不能帮模型"
        "抵抗深层网络里的特征消失问题。")

# ---------------------------------------------------------------- 2 动机
s = new("一、问题：模型越深，特征越容易消失", "每一层的残差相加，会把不同 token 的表示往「平均」的方向拉")
card(s, 0.65, 1.75, 5.7, 2.05, "现象",
     ["· 层数增加后，性能不再提升甚至下降",
      "· 相邻 token 的隐状态余弦相似度逐层升高",
      "· 表示的有效秩（参与率）随深度衰减"], LGRAY, BLUE)
card(s, 6.95, 1.75, 5.7, 2.05, "我们的观察",
     ["· 同一位置不同 token 的表示趋同",
      "· 深层注意力退化为近似均匀分布",
      "· 有效特征被「残差平均」抹平"], LGRAY, RED)
textbox(s, 0.65, 4.15, 12.0, 0.4, [("核心判断", 16, True, NAVY, 0)])
card(s, 0.65, 4.55, 12.0, 1.85, "",
     ["特征的消失发生在「传递」环节，而不是「提取」环节。",
      "标准 Transformer 的残差流只有一条通道，所有 token 共用同一个 d 维空间；",
      "当层数加深，这条通道被反复平滑，个体特征就被平均掉了。"], LBLUE, BLUE, hs=1, bs=15)
textbox(s, 0.65, 6.55, 12.0, 0.4,
        [("【此处可放：逐层有效秩曲线图 —— 待填】", 12, False, RED, 0)])
note(s, "先说问题。我们注意到一个现象：模型变深之后性能反而不涨了。我们认为是特征在 block 之间"
        "传递时消失了——残差是一条单一通道，反复相加相当于不断做平滑，最后不同 token 的表示趋于一致。"
        "换句话说，问题出在「保留」而不是「提取」。")

# ---------------------------------------------------------------- 3 核心思想
s = new("二、核心思想：保留特征 + 提取特征", "借鉴 MLP 的「先升维、再降维」")
card(s, 0.65, 1.7, 3.85, 2.3, "① 升维（保留）",
     ["把 1×d 词向量扩展为 r×d 词矩阵", "行维度 = 额外的特征空间",
      "不同行可以承载不同视角"], LGREEN, GREEN)
card(s, 4.75, 1.7, 3.85, 2.3, "② 处理（提取）",
     ["多维注意力：跨行 + 跨 token 交换", "MLP：权重共享、每行独立偏置",
      "r² 张图 = 行维的升维再降维"], LGRAY, BLUE)
card(s, 8.85, 1.7, 3.85, 2.3, "③ 降维（读出）",
     ["残差读出：r 行得分加权求和", "压缩回标准词表分布",
      "最差情况退化到 r=1"], LORANGE, ORANGE)
textbox(s, 0.65, 4.25, 12.0, 0.4, [("与 MLP 的同构关系", 16, True, NAVY, 0)])
table(s, 0.65, 4.75, 12.0, [
    ["模块", "维度变化", "展开倍数", "作用"],
    ["MLP（特征维）", "d → 4d → d", "4×", "在特征维度上做非线性组合"],
    ["多维注意力（行维）", "r → r² → r", "r×", "在行维度上做跨行、跨 token 的语义交换"],
], col_w=[2.4, 2.4, 1.4, 5.8], fs=13)
note(s, "我们的思路是两件事：保留和提取。保留靠升维——借鉴 MLP 先升维再降维的做法，"
        "但升的是「行」这个维度而不是特征维度；提取靠多维注意力，它天然会把 r 行先展开成 r² 个中间量"
        "再收回来，和 MLP 的 4 倍展开是同一个结构。")

# ---------------------------------------------------------------- 4 词向量 -> 词矩阵
s = new("三、词向量 → 词矩阵：广播 + 行偏移", "所有 token 先附着在一个共享的行基上，再进入 block")
textbox(s, 0.65, 1.62, 12.0, 0.4, [("计算方式", 15, True, NAVY, 0)])
def formula_box(x, y, w, h, lines, fc=LGRAY, ec=BLUE, fs=14):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid(); b.fill.fore_color.rgb = fc
    b.line.color.rgb = ec; b.line.width = Pt(1.2); b.shadow.inherit = False
    b.adjustments[0] = 0.08
    tb = s.shapes.add_textbox(Inches(x + 0.18), Inches(y), Inches(w - 0.36), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    first = True
    for txt, bold, color in lines:
        p_ = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p_.alignment = PP_ALIGN.LEFT
        p_.space_after = Pt(6)
        r_ = p_.add_run(); r_.text = txt
        set_font(r_, fs, bold, color)

formula_box(0.65, 1.95, 6.1, 1.5, [
    ("h = wte[token] + wpe[pos]      (1×d)", False, NAVY),
    ("X[i] = h + row_emb[i]          (r×d, i = 0…r−1)", True, NAVY)], fs=14)
formula_box(7.05, 1.95, 5.6, 1.5, [
    ("等价于：X = 1·hᵀ + row_emb", False, NAVY),
    ("残差形式：token 加在固定的行基上", False, NAVY)], LBLUE, fs=14)
card(s, 0.65, 3.55, 5.9, 2.4, "为什么用残差形式",
     ["· 初始化即等价于标准 Transformer（r=1）",
      "· 每行 = 共享的 token 语义 + 该行固定的偏移",
      "· row_emb 用 QR 正交初始化，4 行严格正交",
      "· 训练中各行按梯度自行分化"], LGREEN, GREEN)
card(s, 6.85, 3.55, 5.8, 2.4, "行维度带来了什么",
     ["· 一个额外的空间轴，供不同「视角」并列",
      "· 注意力可以在行之间交换语义",
      "· 读出时可以选择性聚合，而不是被平均",
      "· 提供了「退化安全阀」，见后页"], LORANGE, ORANGE)
textbox(s, 0.65, 6.2, 12.0, 0.5,
        [("实测：row_emb 初始化时行间余弦 0.000、有效秩 = r（4.0000 / 4）", 12, False, GRAY, 0)])
note(s, "具体怎么做？一个 token 查表得到一个 1×d 向量，我们把它广播到 r 行，再加上一个全局共享的行偏移"
        "row_emb。也就是说每个 token 都先附着在这个行基上，再进 block。这里用的是残差形式，"
        "所以初始化的时候和标准 Transformer 完全等价。")

# ---------------------------------------------------------------- 5 行维度示意
s = new("三（续）：一个 token 的 r × d 语义矩阵", "r=2 时的示意")
for i, (yy, col, lab) in enumerate([(2.1, BLUE, "第 0 行"), (4.35, ORANGE, "第 1 行")]):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(2.2), Inches(yy), Inches(5.2), Inches(1.0))
    b.fill.solid(); b.fill.fore_color.rgb = LBLUE if i == 0 else LORANGE
    b.line.color.rgb = col; b.line.width = Pt(1.4); b.shadow.inherit = False
    textbox(s, 2.35, yy + 0.1, 4.9, 0.8, [(f"{lab}  =  h（共享）+ row_emb[{i}]", 15, True, col, 0)])
textbox(s, 3.9, 3.22, 2.2, 0.9, [("同一 token 的两行", 12, False, GRAY, 0), ("（并列，非派生）", 11, False, GRAY, 0)], align=PP_ALIGN.CENTER)
box = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(7.8), Inches(2.1), Inches(4.9), Inches(2.35))
box.fill.solid(); box.fill.fore_color.rgb = LGRAY
box.line.color.rgb = BLUE; box.line.width = Pt(1.4); box.shadow.inherit = False
textbox(s, 8.0, 2.28, 4.5, 2.1, [
    ("行间差异 = row_emb[0] − row_emb[1]", 14, True, NAVY, 10),
    ("· 与 token 无关（对所有 token 相同）", 12, False, GRAY, 4),
    ("· 初始化：两行正交，余弦 0", 12, False, GRAY, 4),
    ("· 训练后：实测余弦 ≈ −0.82（对立双视角）", 12, False, RED, 4),
    ("· 有效秩从 2.0000 降到 ≈1.6", 12, False, RED, 0)])
textbox(s, 0.65, 5.85, 12.0, 0.6,
        [("行偏移是「加法」，只有经过 block 内的非线性后才会变成 token 相关的差异 —— 这是后文诊断的依据。",
          13, False, GRAY, 0)])
note(s, "这张图是一个 token 的语义矩阵长什么样。两行都是共享的 token 语义加上各自的行偏移，"
        "所以行间差异一开始是一个与 token 无关的常量。这个常量要经过 block 里的非线性，"
        "才会变成真正依赖 token 的分化——这一点后面诊断时会再提到。")

# ---------------------------------------------------------------- 6 多维注意力
s = new("四、多维注意力：同时做跨行与跨 token 的语义交换", "r² 张注意力图，softmax 严格沿 token 轴")
card(s, 0.65, 1.7, 5.5, 2.55, "计算",
     ["· 每个头、每对 (行 i, 行 j) 一张注意力图",
      "· softmax 严格沿 token 轴（保证是「注意」）",
      "· 得到 r² 张图，对应 r² 个中间向量",
      "· 对 j 求和、整体除以 r 收回 r 行"], LGRAY, BLUE)
card(s, 6.45, 1.7, 6.2, 2.55, "意义",
     ["· 一个操作里同时完成两种混合：",
      "   跨 token：同一行内不同位置的语义",
      "   跨行：同一位置不同视角的语义",
      "· 相当于在行维度上做 r → r² → r 的展开"], LGREEN, GREEN)
textbox(s, 0.65, 4.45, 12.0, 0.4, [("与标准注意力的关系", 15, True, NAVY, 0)])
table(s, 0.65, 4.9, 12.0, [
    ["", "标准注意力", "多维注意力（本工作）"],
    ["得分形状", "L × L", "L × L × r × r"],
    ["softmax 维度", "token 轴", "token 轴（对每个 (i,j) 独立）"],
    ["输出", "1×d", "r×d（对 j 求和 ÷ r）"],
    ["r = 1 时", "—", "严格退化为标准注意力"],
], col_w=[2.6, 4.2, 5.2], fs=13)
note(s, "为了适配这种异形的语义矩阵，我们提出了多维注意力。它每个头、每一对行都会算出一张注意力图，"
        "一共 r² 张，softmax 仍然严格沿着 token 轴。这样一次操作里既做了跨 token 的混合，"
        "也做了跨行的混合。当 r=1 时它严格退化回标准注意力。")

# ---------------------------------------------------------------- 7 残差读出
s = new("五、残差读出：r 行以残差形式压缩成一行", "以第一行为主，r−1 个可学习参数控制其余各行并入第一行的比例；权重和恒为 1")
card(s, 0.65, 1.68, 6.35, 2.5, "压缩方式",
     ["· 词表只有一份 1×d 向量 e，第 i 行得分 sᵢ = Xᵢ · e",
      "· 压缩：s = s₀ + Σ αₖ (sₖ − sₖ₋₁)",
      "· α 是 r−1 个可学习参数，控制第 k 行残差并入第一行的比例",
      "· 展开后权重 w 之和恒为 1",
      "· 最后 s 与词表求内积，得到概率分布"], LGRAY, BLUE, bs=13)
card(s, 7.3, 1.68, 5.35, 2.5, "关键性质",
     ["· 可退化：α 全为 0 时只用第一行 → 严格退化为 r=1",
      "· 可学习：α 自己决定其余 r−1 行贡献多少",
      "· 不放大尺度：权重和为 1，logits 量级不变",
      "· 实测第一行权重最大，即「以第一行为主」"], LORANGE, ORANGE, bs=12.5)
textbox(s, 0.65, 4.32, 12.0, 0.4, [("实测权重的展开形式（训练后的实际取值）", 14.5, True, NAVY, 0)])
table(s, 0.65, 4.78, 8.2, [
    ["模型", "w₀", "w₁", "w₂", "w₃", "解读"],
    ["r = 4（10B 末）", "1.053", "−1.232", "1.624", "−0.446", "第 0 行主导"],
    ["r = 2（7.9B）", "0.735", "0.265", "—", "—", "第 0 行占 3/4"],
], col_w=[2.4, 1.2, 1.2, 1.2, 1.2, 2.2], fs=12, row_h=0.42)
card(s, 9.05, 4.72, 3.6, 1.75, "观察",
     ["权重没有退化成 1 / 0",
      "形成以第一行为主的稳定分工"], LGREEN, GREEN, hs=12.5, bs=11.5)
note(s, "读出这一层。我们的词表是一维的，每个词只有一份 1×d 向量，所以第 i 行的得分就是该行与词表的内积。"
        "接下来把 r 行压缩成一行：以第一行为主，由 r−1 个可学习参数控制其余 r−1 行以残差形式并入第一行的比例，"
        "展开后所有权重之和恒为 1，所以不会改变 logits 的量级。"
        "当这些参数全为 0 时，就只用第一行，严格退化成标准 Transformer——这是我们的安全阀。"
        "实测里 r=4 时第一行的权重是 1.053，确实是最大的；r=2 时是 0.735。"
        "权重没有退化成 1 和 0，说明模型主动保留了其余行。")

# ---------------------------------------------------------------- 8 架构全貌
s = new("六、架构全貌")
def flow_box(x, y, w, h, txt, fc, ec, fs=12, bold=False):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid(); b.fill.fore_color.rgb = fc
    b.line.color.rgb = ec; b.line.width = Pt(1.3); b.shadow.inherit = False
    textbox(s, x + 0.08, y + 0.06, w - 0.16, h - 0.12, [(txt, fs, bold, NAVY, 0)],
            align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
def harrow(x, y, w=0.42):
    a = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(0.26))
    a.fill.solid(); a.fill.fore_color.rgb = RGBColor(0x9A, 0xA8, 0xBE); a.line.fill.background()

flow_box(0.5, 1.95, 1.9, 0.85, "token ids", LGRAY, GRAY)
harrow(2.45, 2.25)
flow_box(2.95, 1.95, 2.1, 0.85, "wte + wpe\n1 × d", LBLUE, BLUE)
harrow(5.1, 2.25)
flow_box(5.6, 1.95, 2.5, 0.85, "广播 + row_emb\nr × d", LORANGE, ORANGE, bold=True)
harrow(8.15, 2.25)
flow_box(8.65, 1.95, 2.0, 0.85, "Blocks × 12", LGREEN, GREEN)
harrow(10.7, 2.25)
flow_box(11.2, 1.95, 1.75, 0.85, "残差读出\n→ 1 × d", LRED, RED)
textbox(s, 0.5, 3.05, 12.4, 0.4, [("单个 Block 内部", 14, True, NAVY, 0)])
flow_box(0.5, 3.5, 2.3, 1.0, "LN1\n× 每行增益", LGRAY, GRAY)
harrow(2.85, 3.87)
flow_box(3.3, 3.5, 3.2, 1.0, "多维注意力\nr² 张图，softmax 沿 token，÷r", LBLUE, BLUE, 11)
harrow(6.55, 3.87)
flow_box(7.0, 3.5, 1.6, 1.0, "+ 残差", LGRAY, GRAY)
harrow(8.65, 3.87)
flow_box(9.1, 3.5, 1.5, 1.0, "LN2\n× 每行增益", LGRAY, GRAY)
harrow(10.65, 3.87)
flow_box(11.1, 3.5, 1.85, 1.0, "MLP\n共享权重\n+ 每行偏置", LHALL if False else LGREEN, GREEN, 10)
textbox(s, 0.5, 4.75, 12.4, 0.4, [("读出与输出", 14, True, NAVY, 0)])
flow_box(0.5, 5.2, 3.0, 0.95, "r 行 logits\n(B,T,r,V)", LRED, RED, 11)
harrow(3.55, 5.55)
flow_box(4.0, 5.2, 3.6, 0.95, "残差加权 Σwᵢ·logitsᵢ\nΣw = 1", LRED, RED, 11, True)
harrow(7.65, 5.55)
flow_box(8.1, 5.2, 2.4, 0.95, "词表分布\n(B,T,V)", LGRAY, GRAY, 11)
textbox(s, 10.75, 5.15, 2.2, 1.0, [("r=1 时：", 11, True, GRAY, 2), ("全程严格等价于\n标准 Transformer", 11, False, GRAY, 0)])
note(s, "整体结构就是这样：token 查表得到词向量，广播到 r 行并加上行偏移，进入 12 层 block，"
        "最后用残差读出得到词表分布。block 内部是 LN、多维注意力、再 LN、MLP，"
        "MLP 的权重跨行共享但每行有独立偏置。当 r=1 时，整条链路严格等于标准 Transformer。")

# ---------------------------------------------------------------- 9 参数量
s = new("七、参数量与可比性", "与 GPT-2 124M 同预算")
table(s, 0.65, 1.75, 12.0, [
    ["配置", "r", "参数量", "vs GPT-2 124M"],
    ["标准 GPT-2 124M", "1", "124,439,808", "1.000×"],
    ["本工作（r=4，10B 实验）", "4", "125,057,283", "1.005×"],
    ["本工作（r=2，当前实验）", "2", "124,662,529", "1.002×"],
], col_w=[4.6, 1.2, 3.0, 3.2], fs=14)
card(s, 0.65, 3.55, 5.9, 2.3, "增量来自哪里",
     ["· 每行 q/k/v 独立偏置",
      "· 每行 LN 增益（2 组）",
      "· 行内混行矩阵 B",
      "· MLP 每行偏置",
      "· 合计仅 +0.2% ~ +0.5%"], LGRAY, BLUE)
card(s, 6.85, 3.55, 5.8, 2.3, "所以对比是公平的",
     ["· 与 llm.c 的 GPT-2 124M 几乎同参数",
      "· 同数据（FineWeb-10B）、同 tokenizer",
      "· 同 batch（0.5M token/步）、同优化器",
      "· 同验证文件（fineweb_val_000000.bin）"], LGREEN, GREEN)
textbox(s, 0.65, 6.1, 12.0, 0.5,
        [("注：本工作早期版本曾引入行归一化等机制，最终版本已全部移除，仅保留原作者设计。", 12, False, GRAY, 0)])
note(s, "参数量上我们是 1.24 亿，和 GPT-2 124M 基本一模一样，多出来的 0.2% 到 0.5% 全部来自逐行的小参数。"
        "数据、tokenizer、batch、优化器、验证文件也都和 llm.c 一致，所以这个对比是公平的。")

# ---------------------------------------------------------------- 10 实验设置
s = new("八、实验设置：两个尺度")
table(s, 0.65, 1.75, 6.1, [
    ["项目", "设置"],
    ["数据", "FineWeb-10B（99 个 100M 分片）"],
    ["验证", "fineweb_val_000000.bin（100M）"],
    ["每步 token", "524,288（512 序列 × 1024）"],
    ["步数", "19,080（≈10.0B token）"],
    ["优化器", "AdamW(0.9,0.95)，wd 0.1，clip 1.0"],
    ["学习率", "warmup 700 → 余弦 6e-4 → 0"],
    ["精度", "bf16"],
], col_w=[1.5, 4.6], fs=12, row_h=0.42)
table(s, 7.1, 1.75, 5.6, [
    ["项目", "设置"],
    ["硬件", "2 × RTX 4090（24GB）"],
    ["并行", "DDP，手写梯度 all-reduce"],
    ["层数 / 宽度", "12 层 / 768"],
    ["头数", "12（头维 64）"],
    ["上下文", "1024"],
    ["r=4 速度", "24.7 s/步（21k tok/s）"],
    ["r=2 速度", "11.5 s/步（45k tok/s）"],
], col_w=[1.6, 4.0], fs=12, row_h=0.42)
card(s, 0.65, 5.15, 5.9, 1.55, "小模型（MiniMind）设置",
     ["vocab 6400 · d 512 · 8 层 · ≈26M 参数",
      "同一数据、同一 token 量、同一验证集，只改 r"], LGREEN, GREEN, hs=13, bs=11.5)
card(s, 6.85, 5.15, 5.8, 1.55, "与 llm.c 配方的对齐",
     ["峰值 LR 6e-4、warmup 700、余弦退火到 0、wd 0.1、clip 1.0、bf16",
      "唯一差异：token 预算 10.0B，llm.c 为 10.25B（少 2.5%）"], LBLUE, BLUE, hs=13, bs=11.5)
note(s, "实验设置：FineWeb-10B，每步 52 万 token，一共 19080 步大约 100 亿 token。"
        "优化器和学习率排程完全沿用 llm.c 的 GPT-2 配方。硬件是两张 4090。"
        "需要说明的是我们的 token 预算是 100 亿，比 llm.c 的 102.5 亿少 2.5%。")

# ---------------------------------------------------------------- 11 r=1 vs r=4
s = new("十、优势随训练扩大：数据越多，r=4 领先越多", "MiniMind 配对比较，按相同新数据量分箱（Δppl = r4 − r1，负值 = r4 更好）")
chart_png = os.path.join(HERE_DIR, "fig_mm_trend.png")
if os.path.exists(chart_png):
    s.shapes.add_picture(chart_png, Inches(0.5), Inches(1.7), width=Inches(7.7))
card(s, 8.3, 1.66, 4.4, 1.5, "趋势检验（剔除冷启动）",
     ["Δppl 每 100M 扩大 −0.0058",
      "t = −17.16（高度显著）"], LGREEN, GREEN, hs=12.5, bs=11.5)
card(s, 8.3, 3.28, 4.4, 1.5, "top-1 / top-5 同步",
     ["58.62% → 58.96%（+0.34pp）",
      "78.67% → 79.05%（+0.38pp）"], LBLUE, BLUE, hs=12.5, bs=11.5)
card(s, 8.3, 4.9, 4.4, 1.35, "分箱走势",
     ["−0.103 → −0.214，单调加深",
      "说明优势不是固定偏移"], LORANGE, ORANGE, hs=12.5, bs=11.5)
textbox(s, 0.55, 6.15, 12.0, 0.7,
        [("读法：在 100–300M 数据处 r=4 只领先 0.10 ppl；到 1500–1700M 处扩大到 0.21 ppl，翻了一倍。",
          12.5, False, GRAY, 0)])
note(s, "这一页回答一个关键问题：r=4 的优势是不是固定的？答案是不是。"
        "我们把两条曲线按相同的新数据量对齐、分箱统计：在 100 到 300M 数据处，r=4 只领先 0.103 个 ppl；"
        "随着数据量增加，这个差距一路扩大到 0.21 左右，最后稳定在 0.21 到 0.214。"
        "做趋势检验，每 100M 数据差距扩大 0.0058，t 值负 17.16，非常显著。"
        "top-1 和 top-5 也是同步的。所以我们的结论是：行维度不是一开始就有用，"
        "它需要足够的数据才能学出来，越往后越体现出价值——这正好对应我们最初的问题："
        "如果特征在深层被平均掉，那么多一个行维度就多一条保留特征的通道。")
s = new("十一、结果二：r 越大越难训练（r=2 优于 r=4）", "同一模型宽度下，行数增加会让优化变难")
table(s, 0.65, 1.72, 12.0, [
    ["token", "r = 4（10 段余弦）", "r = 2（单条余弦）", "差值 (r2 − r4)"],
    ["1B", "3.8868", "3.8396", "−0.047"],
    ["2B", "3.7057", "3.6430", "−0.063"],
    ["3B", "3.6110", "3.5415", "−0.069"],
    ["4B", "3.5530", "3.4776", "−0.075"],
    ["6B", "3.4356", "3.3924", "−0.043"],
    ["8B", "3.4161", "3.3456", "−0.071"],
], col_w=[1.8, 3.4, 3.4, 3.0], fs=13, row_h=0.38)
card(s, 0.65, 4.55, 5.9, 1.9, "结论",
     ["· 每一个 token 位置 r=2 都更低，平均低 0.055",
      "· r 从 4 降到 2 并没有变差",
      "· 说明 r 的收益被训练难度抵消了"], LGREEN, GREEN, bs=13)
card(s, 6.85, 4.55, 5.8, 1.9, "解读",
     ["r 越大，行之间的耦合越多，越难优化",
      "同样的优化预算下小 r 收敛更快",
      "r 的收益需要更多数据或更优超参才释放"], LORANGE, ORANGE, bs=13)
note(s, "这一页是同 token 位置上的对比：r=2 和 r=4 在同一预算下，r=2 在每一个位置都更低，平均低 0.055。"
        "也就是说，把 r 从 4 降到 2，效果没有变差反而更好。"
        "我们的解释是：r 越大，行之间的耦合越多，优化越困难；在同样的优化预算下，小 r 收敛得更快。"
        "这与前面 MiniMind 的结论并不矛盾——那边说的是数据足够时 r=4 的优势会显现，"
        "这里说的是同样的数据量下，大 r 需要更好的超参才能兑现。")

# ---------------------------------------------------------------- 13 与外部对比
s = new("十二、与公开结果的对比", "同一验证文件 fineweb_val_000000.bin；本工作为 10M token 全量口径")
table(s, 0.65, 1.66, 12.0, [
    ["模型", "token 预算", "验证损失", "ppl", "采样方式"],
    ["OpenAI 官方 GPT-2 124M", "—", "3.4554", "31.67", "—"],
    ["llm.c 复现 GPT-2 124M", "10.25B", "3.2583", "26.01", "顺序切块"],
    ["本工作 r=4", "10.00B", "3.3245", "27.78", "随机抽窗"],
    ["本工作 r=2（随机抽窗）", "10.00B", "3.3117", "27.43", "随机抽窗"],
    ["本工作 r=2（顺序切片）", "9.16B", "进行中", "—", "顺序切片"],
], col_w=[4.2, 2.0, 1.9, 1.5, 2.4], fs=12.5, row_h=0.4)
card(s, 0.65, 4.35, 6.35, 2.35, "与 llm.c 的差距",
     ["· 本工作最好成绩 3.3117（r=2，随机抽窗，10B）",
      "· llm.c 3.2583，差 0.053；官方 GPT-2 3.4554，我们好 0.144",
      "· token 预算：我们 10.00B，llm.c 10.25B（少 2.5%）",
      "· 参数量：我们 124.66M，llm.c 124.44M（+0.18%）",
      "· 超参：逐项沿用 llm.c 的 GPT-2 配方，未针对本架构调过"], LBLUE, BLUE, hs=13.5, bs=11.5)
card(s, 6.85, 4.35, 5.8, 2.35, "两种采样方式的实测对比",
     ["· 随机抽窗（覆盖 64%）：3.3117",
      "· 顺序切片（覆盖 100%）：9.16B 时 3.3487，仍在训练",
      "· 同 token 处随机抽窗一直更低，差距约 0.03",
      "· 待两轮都跑完后用同一 10M 口径复核"], LORANGE, ORANGE, hs=13.5, bs=11.5)
note(s, "和公开结果对比。官方 GPT-2 是 3.4554，llm.c 是 3.2583，我们最好的成绩是 3.3117。"
        "我们明显好于官方权重，但还没有低于 llm.c，差 0.053。"
        "token 预算我们少 2.5%，参数量基本一样，超参是逐项沿用 llm.c 的 GPT-2 配方、没有针对本架构调过。"
        "另外一组对照是采样方式：随机抽窗 64% 覆盖的终值是 3.3117；"
        "顺序切片 100% 覆盖的版本跑到 91.6 亿 token 时是 3.3487，仍在训练中。"
        "在相同 token 位置，随机抽窗一直略低约 0.03。这个结果与我们的初始预期相反，"
        "需要在两轮都跑完后用同一个 10M 口径再复核一次。")

# ---------------------------------------------------------------- 14 MiniMind
s = new("九、小规模复现：MiniMind（26M）上 r=4 全面优于 r=1", "同一数据、同一协议、同一验证集")
table(s, 0.65, 1.66, 6.25, [
    ["模型", "参数量", "步数", "val ppl"],
    ["MiniMind r=1", "25,840,640", "29,954", "6.832"],
    ["MiniMind r=4", "25,946,627", "29,703", "6.624"],
    ["差值", "+0.41%", "−251", "−0.208"],
], col_w=[2.4, 2.1, 1.4, 1.5], fs=12, row_h=0.4)
pic = os.path.join(HERE_DIR, "fig_mm_ppl.png")
if os.path.exists(pic):
    s.shapes.add_picture(pic, Inches(7.15), Inches(1.62), width=Inches(5.6))
card(s, 0.65, 3.62, 6.25, 1.2, "配对比较（326 个等数据量点）",
     ["r=4 更优：326 / 326　Δppl 均值 −0.191，中位 −0.205"], LGREEN, GREEN, hs=12.5, bs=12)
card(s, 0.65, 5.0, 6.25, 1.2, "趋势检验（剔除冷启动）",
     ["Δppl 每 100M 扩大 −0.0058（t = −17.2），优势随数据量增长"], LBLUE, BLUE, hs=12.5, bs=12)
card(s, 7.15, 4.05, 5.6, 2.15, "分层诊断（r=4 终态）",
     ["row_emb 有效秩 3.845 / 4",
      "混行矩阵 B 有效秩 3.968 / 4",
      "逐层激活秩 1.79 → 2.35（随深度上升）"], LORANGE, ORANGE, hs=12.5, bs=11.5)
note(s, "为了验证这个现象不是偶然，我们在 MiniMind 上做了复现。小模型 2600 万参数、词表 6400、8 层，"
        "几小时就能跑完一组，所以适合做多组对照。这是同一份数据、同一个协议下的验证 ppl 曲线："
        "红线是 r=4，蓝线是 r=1，从大约一万步之后 r=4 就一直在下面，最终 6.624 对 6.832。"
        "我们把两条曲线按相同的数据量做了配对比较，326 个点里 r=4 全部更优，平均低 0.19 个 ppl，"
        "而且这个差距随数据量在扩大。另外从分层诊断看，r=4 的行结构确实被用起来了："
        "row_emb 的有效秩是 3.845（满分 4），逐层激活秩也随深度上升。")

# ---------------------------------------------------------------- 15 诊断
s = new("十三、诊断：模型自己学出了「主读 + 辅读」", "r=2 训练到 7.9B token 的实测")
table(s, 0.65, 1.72, 7.4, [
    ["指标", "2.1B", "4.6B", "6.2B", "7.9B"],
    ["读出权重 w₀", "0.7497", "0.7335", "0.7343", "0.735"],
    ["row_emb 有效秩", "1.7198", "1.5731", "1.5684", "≈1.57"],
    ["row_emb 行间余弦", "−0.694", "−0.819", "−0.823", "≈−0.82"],
    ["激活行秩 / r", "1.65", "1.68", "1.68", "1.675"],
], col_w=[2.6, 1.6, 1.6, 1.6, 1.6], fs=12, row_h=0.4)
card(s, 8.35, 1.72, 4.3, 2.3, "三个结论",
     ["① 两行没有塌成一行",
      "② 权重稳定在 0.735，未退化到 1",
      "③ 两行近乎反向，形成对立视角"], LGREEN, GREEN, hs=13, bs=12)
card(s, 0.65, 4.25, 5.9, 2.1, "这意味着",
     ["模型没有把 r 维度浪费掉",
      "它主动选择了「主 + 辅」的分工",
      "说明行维度确实被用来承载不同特征"], LBLUE, BLUE, bs=13)
card(s, 6.85, 4.25, 5.8, 2.1, "但也说明",
     ["行间差异仍然偏小（余弦 −0.82、秩 1.57/2）",
      "共享成分（token 语义、共享权重）",
      "仍在把各行往相关方向拉"], LORANGE, ORANGE, bs=13)
note(s, "这是训练过程的诊断。我们看三个指标：读出权重、row_emb 的有效秩、行间余弦。"
        "权重稳定在 0.735 并没有一路涨到 1，说明模型没有退化成只用一行；"
        "两行的余弦从 −0.69 走到 −0.82，形成了一正一反的两个视角。"
        "但另一方面，秩只有 1.57（满分 2），说明行间差异还是偏小，共享成分仍在把各行拉向相关。")

# ---------------------------------------------------------------- 16 效率
s = new("十四、效率瓶颈：五维张量与 bf16", "我们认为这部分开销是底层实现问题，不是架构问题")
card(s, 0.65, 1.7, 6.1, 2.6, "现状",
     ["· 注意力张量天然是 5 维 (B,H,r,r,L)",
      "· bf16 加速算子目前只支持 4 维",
      "· 只能拆成 r 个 4 维张量分别计算",
      "· 数据因此要跑 r 次显存↔计算单元搬运"], LRED, RED, bs=13)
card(s, 6.95, 1.7, 5.7, 2.6, "如果底层支持 5 维",
     ["· 只需一次搬运与一次调度",
      "· kernel launch 次数从 r 次降到 1 次",
      "· 预期吞吐显著提升",
      "· 这是工程优化，不需要改架构"], LGREEN, GREEN, bs=13)
table(s, 0.65, 4.55, 12.0, [
    ["配置", "每步耗时", "吞吐", "实现", "备注"],
    ["r = 4（本工作）", "24.7 s", "21k tok/s", "PyTorch", "行开销 ∝ r²"],
    ["r = 2（本工作）", "11.6 s", "45k tok/s", "PyTorch", "行开销 ∝ r²"],
    ["GPT-2 124M（官方 llm.c）", "2.65 s", "196k tok/s", "CUDA kernel", "**同机实测**"],
], col_w=[3.4, 2.2, 2.2, 2.2, 2.2], fs=12.5, row_h=0.4)
textbox(s, 0.65, 6.3, 12.0, 0.7,
        [("同机实测：官方 llm.c（CUDA）在 2×4090 上 2.65 s/步、196k tok/s；我们的 PyTorch 实现在 r=2 时 11.6 s/步、45k tok/s。",
          11.5, False, GRAY, 0)])
textbox(s, 0.65, 6.85, 12.0, 0.4,
        [("即：同一硬件上实现层面的差距约 4.3 倍，与行维度开销是两个独立的因素。", 11.5, False, GRAY, 0)])
note(s, "最后说一下效率。我们的注意力张量天然是五维的，但 bf16 的加速算子目前只支持四维，"
        "所以只能拆成 r 个四维张量，数据要多跑 r 次搬运。我们认为这是底层实现的问题："
        "如果算子能直接支持五维注意力，只需要一次搬运，效率会大幅提高，而架构本身不需要改。")

# ---------------------------------------------------------------- 17 结论
s = new("十五、结论与未来工作")
card(s, 0.65, 1.7, 6.1, 2.68, "结论",
     ["① 提出把词向量扩展为 r×d 语义矩阵的框架；",
      "② 多维注意力同时完成跨行与跨 token 语义交换；",
      "③ 残差读出保证最差情况退化到 r=1；",
      "④ r=4 在充分训练后稳定优于 r=1，且在",
      "     MiniMind 上复现；",
      "⑤ 在 GPT-2 同预算下达到接近 llm.c 的结果。"], LGREEN, GREEN, bs=13)
card(s, 6.95, 1.7, 5.7, 2.68, "局限",
     ["① r 越大越难训练，需要更多数据或更优超参；",
      "② 行间差异仍偏小（秩 1.57/2）；",
      "③ 五维注意力缺少底层算子支持，效率受限；",
      "④ 目前只在一个数据集（FineWeb）上验证。"], LORANGE, ORANGE, bs=13)
card(s, 0.65, 4.55, 6.1, 2.45, "未来工作 · 训练与规模",
     ["· 为行维度单独调超参（学习率、warmup、权重衰减）",
      "· 在更多数据集与更多规模上验证",
      "· 推动五维注意力算子支持，释放效率"], LBLUE, BLUE, hs=13.5, bs=12)
card(s, 6.95, 4.55, 5.7, 2.45, "未来工作 · 扩展手段",
     ["现在的做法：把语义 token 广播到 row_emb 的每一行",
      "· 备选一：额外训一个 1×r 向量，与 1×d 外积成 r×d",
      "· 备选二：把上一步读出压缩后的行回填到第 0 行",
      "· 目标：在这类手段中搜出最优的扩展方式"], LGREEN, GREEN, hs=13.5, bs=11.5)
note(s, "总结一下。我们提出了把词向量扩展成语义矩阵的框架，配套多维注意力和残差读出，"
        "保证最差也能退化回标准 Transformer。实验上 r=4 在充分训练后稳定优于 r=1，"
        "在 GPT-2 同预算下接近 llm.c 的结果。局限也很清楚：r 越大越难训、行间差异还是偏小、"
        "五维算子缺支持。未来会针对行维度单独调超参，并在更多数据集上验证。")

# ---------------------------------------------------------------- 18 结束
s = prs.slides.add_slide(BLANK)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
textbox(s, 0, 2.9, 13.333, 1.2, [("谢谢，请批评指正", 40, True, WHITE, 0)], align=PP_ALIGN.CENTER)
textbox(s, 0, 4.2, 13.333, 0.6, [("Q & A", 20, False, RGBColor(0x9F, 0xB6, 0xDA), 0)], align=PP_ALIGN.CENTER)
note(s, "以上就是我的汇报，请各位老师批评指正。")

# ---- 调整顺序：小规模复现（MiniMind）排在 GPT-2 结果之前 ----
_sld = prs.slides._sldIdLst
_items = list(_sld)
_mm = _items[13]          # 当前第 14 页 = MiniMind（九、小规模复现）
_sld.remove(_mm)
_sld.insert(10, _mm)      # 插到第 11 位（索引 10）

prs.save(OUT)
print("  已保存", OUT, "  共", len(prs.slides.__iter__.__self__._sldIdLst), "页")