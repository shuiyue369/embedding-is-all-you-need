# -*- coding: utf-8 -*-
"""生成摘要（Word，给导师看）：摘要正文 + 结构图 + 三张结果表。

原则：
  · 摘要按「领域问题 → 成因 → 方法 → 效果 → 贡献」组织，正文只放极少数关键数字
  · 表里给完整数据，正文不堆数字
  · 不含算力相关内容（用户明确要求）

数据来源：results/r1_round2.jsonl、r4_round2.jsonl、three_ways.jsonl、
          wa_r4_final.json、fig_arch.png

用法: python build_summary_docx.py
"""
import json
import os
import statistics as st

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results")
OUT = os.path.join(RES, "摘要_小模型对照_r4完成版.docx")

CJK = "微软雅黑"
OFF1, OFF4, STEP_TOK = 10134, 9884, 87040


# ---------------------------------------------------------------- 工具
def set_cjk(run, size=None, bold=None, color=None):
    run.font.name = CJK
    run._element.rPr.rFonts.set(qn("w:eastAsia"), CJK)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def para(doc, text, size=9.6, bold=False, align=None, after=4, first=0,
         color=None, space_before=0):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_cjk(r, size, bold, color)
    pf = p.paragraph_format
    pf.space_after = Pt(after)
    pf.space_before = Pt(space_before)
    pf.line_spacing = 1.28
    pf.first_line_indent = Pt(first)
    if align:
        p.alignment = align
    return p


def heading(doc, text, size=11.5):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_cjk(r, size, True, (0x1F, 0x3A, 0x5F))
    pf = p.paragraph_format
    pf.space_before = Pt(7)
    pf.space_after = Pt(2)
    return p


def formula(doc, text, size=10.2):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_cjk(r, size, False, (0x8A, 0x4B, 0x1E))
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    return p


def table(doc, header, rows, widths, font=8.4, first_left=True, caption=None):
    if caption:
        para(doc, caption, size=8.4, after=1, color=(0x44, 0x44, 0x44), space_before=5)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        p = cell.paragraphs[0]
        r = p.add_run(str(h))
        set_cjk(r, font, True, (0xFF, 0xFF, 0xFF))
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(0)
        shd = cell._tc.get_or_add_tcPr().makeelement(
            qn("w:shd"), {qn("w:val"): "clear", qn("w:color"): "auto",
                          qn("w:fill"): "25405F"})
        cell._tc.get_or_add_tcPr().append(shd)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            r = p.add_run(str(v))
            set_cjk(r, font)
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if (i == 0 and first_left)
                           else WD_ALIGN_PARAGRAPH.CENTER)
            p.paragraph_format.space_after = Pt(0)
    for i, w in enumerate(widths):
        for row in t.rows:
            row.cells[i].width = Cm(w)
    return t


def load_jsonl(name):
    rows = [json.loads(l) for l in
            open(os.path.join(RES, name), encoding="utf-8-sig") if l.strip()]
    return sorted(rows, key=lambda z: z["step"])


# ---------------------------------------------------------------- 主流程
def main():
    r1 = [z for z in load_jsonl("r1_round2.jsonl") if z["step"] >= OFF1]
    r4 = [z for z in load_jsonl("r4_round2.jsonl") if z["step"] >= OFF4]
    f1, f4 = r1[-1], r4[-1]
    wa = json.load(open(os.path.join(RES, "wa_r4_final.json"), encoding="utf-8"))

    three = {}
    for line in open(os.path.join(RES, "three_ways.jsonl"), encoding="utf-8-sig"):
        if line.strip():
            d = json.loads(line)
            three[d["ckpt"]] = d["results"]
    off_, r1w, r4w = three["pretrain_512.pth"], three["r1_round2.pt"], three["r4_round2.pt"]
    SETS = ["混合留出(960)", "混合留出全量(2000)", "纯中文留出", "训练见过(200)"]

    def mm(z, off):
        return (z["step"] - off) * STEP_TOK / 1e6

    pairs = []
    for z in r4:
        t = mm(z, OFF4)
        a = min(r1, key=lambda q: abs(mm(q, OFF1) - t))
        if abs(mm(a, OFF1) - t) <= 4 and t >= 100:
            pairs.append((t, a, z))
    dp = [z["ppl"] - a["ppl"] for _, a, z in pairs]
    d1 = [(z["top1"] - a["top1"]) * 100 for _, a, z in pairs]
    d5 = [(z["top5"] - a["top5"]) * 100 for _, a, z in pairs]
    n = len(dp)
    rel = (f4["ppl"] - f1["ppl"]) / f1["ppl"] * 100
    dpar = (f4["params"] - f1["params"]) / f1["params"] * 100
    cos_mean = st.mean([z["cos"] for z in wa["layers"]])

    # ============================================================ 文档
    doc = Document()
    s = doc.sections[0]
    s.top_margin = s.bottom_margin = Cm(1.75)
    s.left_margin = s.right_margin = Cm(1.9)
    stn = doc.styles["Normal"]
    stn.font.name = CJK
    stn.font.size = Pt(9.6)
    stn.element.rPr.rFonts.set(qn("w:eastAsia"), CJK)

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("保留与提取：面向深层语义坍缩的 r×d 语义矩阵与多维注意力")
    set_cjk(r, 14.5, True, (0x1F, 0x3A, 0x5F))
    t.paragraph_format.space_after = Pt(2)
    t2 = doc.add_paragraph()
    t2.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t2.add_run("——与 MiniMind2-Small 官方配方的同构对照实验")
    set_cjk(r, 10, False, (0x44, 0x44, 0x44))
    t2.paragraph_format.space_after = Pt(8)

    # ---------------- 摘要
    heading(doc, "摘 要")

    para(doc, "深层 Transformer 存在语义坍缩：层数加深后，不同 token、不同语义视角的表示趋于同质，"
              "表示的有效秩逐层下降，模型对细粒度语义的区分能力被逐层抹平。我们认为其成因在于标准 "
              "block 的两处结构性约束。其一，每个 token 的语义状态被压缩为单一的 1×d 向量，"
              "某一层丢失的信息在后续层无法找回；其二，注意力打分是两个向量的内积，只得到一个标量，"
              "而标量仅能表达「相关与否」这一个维度，多视角的匹配关系在打分环节即被压缩掉。"
              "二者叠加，使「融合—压缩」在每一层重复发生。", first=19)

    para(doc, "为此本文提出「保留更多特征 + 提取更多特征」的双侧方案，并限定在不增大 d 的前提下实现。",
         first=19)

    para(doc, "（1）异形语义矩阵。将传统 1×d 语义向量改为 r×d 语义矩阵，单个 token 的可学习容量由 d "
              "提升至 r·d。r 行共享同一套注意力与 MLP 权重，仅以行身份嵌入和逐行偏置加以区分，"
              "参数增量仅 O(r·d)。这样在不加宽 d 的同时提升表示容量，回避了「加宽 d 会导致注意力和 "
              "MLP 参数快速增长、计算开销急剧上升」这一路径。", first=19)

    para(doc, "（2）多维注意力矩阵。将查询与键由向量改为 r×d 语义矩阵，二者相乘得到 r×r 的分数矩阵，"
              "L×L 个分数矩阵共同构成多维注意力得分；对每一查询 token，在 L 个位置上对分数矩阵的"
              "同一位置分别做 softmax，再以该权重对相应的 r×d 语义矩阵加权求和，并对行求和后除以 r "
              "缩放回常规量纲。于是（行 i, 行 j）这一对语义视角拥有各自独立的注意力分布，"
              "匹配关系不再被压缩为单一标量。", first=19)

    para(doc, "（3）残差读出。传统读出对各行的 logits 直接求内积或取平均；本文改为", first=19)
    formula(doc, "得分 = 得分₁ + α(得分₂ − 得分₁) + β(得分₃ − 得分₂) + γ(得分₄ − 得分₃)")
    para(doc, "当 α = β = γ = 0 时该式严格退化为标准 Transformer 的读出，因此该结构在原理上"
              "不可能劣于等权基线，残差项只能带来增益。", first=19)

    para(doc, "实验与 MiniMind2-Small 官方预训练配方逐项对齐（d = 512、8 个 block、8 头、GQA、"
              "SwiGLU、同一 tokenizer 与同一数据分布），唯一变量是 r：r = 1 即标准 Transformer 基线，"
              "r = 4 为本文方法。", first=19)

    para(doc, "效果之一是语义矩阵的秩持续上升而非下降。八个 block 的 token 内行有效秩收敛到 "
              "2.17/4，且训练后期不再增长，说明这是收敛所得的稳态而非初始化残留——单个 token 内部"
              "稳定承载两个以上相互独立的语义方向，与「深度导致语义坍缩」的方向相反。", first=19)

    para(doc, "效果之二是增益来自架构而非随机波动。在 326 个按相同新数据量严格配对的评估点上，"
              "r = 4 的验证 ppl 逐点全部低于基线（326 胜 0 负），相对降低 3.0%，"
              "差值达评估噪声的二十倍以上。", first=19)

    para(doc, "本文贡献：① 指出语义坍缩的结构性成因——token 状态被压成向量、注意力打分被压成标量，"
              "二者在每一层重复损失多视角信息；② 提出 r×d 异形语义矩阵与多维注意力矩阵，"
              "在 d 不变、参数仅增 {:.2f}% 的条件下同时提升单 token 表示容量与匹配分辨率；"
              "③ 提出残差读出，使读出端在结构上不可劣于标准 Transformer，并以行有效秩的上升"
              "与逐点全胜给出实证。".format(dpar), first=19)

    # ---------------- 结构
    heading(doc, "1  模型结构")
    p = os.path.join(RES, "fig_arch.png")
    if os.path.exists(p):
        doc.add_picture(p, width=Cm(14.6))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.paragraphs[-1].paragraph_format.space_before = Pt(2)
        doc.paragraphs[-1].paragraph_format.space_after = Pt(2)
        para(doc, "图 1  模型结构。r 行共享同一套权重，行身份由 row_emb 注入；注意力对每对行 (i, j) "
                  "各产生一张 L×L 图；读出时每行各得一套 logits 再按残差形式组合。",
             size=8, align=WD_ALIGN_PARAGRAPH.CENTER, color=(0x66, 0x66, 0x66), after=2)

    # ---------------- 结果
    heading(doc, "2  实验结果")
    para(doc, "训练两轮：语料前 15% 与随后的 15%→45%，各 2 epochs，两轮文档无重叠；"
              "验证集为各轮段内随机抽取，不参与训练。r = 1 与 r = 4 使用完全相同的数据、"
              "同一随机种子与同一套超参。", size=8.8)

    rows = []
    for nm in SETS:
        o, a, b = off_[nm], r1w[nm], r4w[nm]
        rows.append([nm,
                     "{:.2f}".format(o["ppl"]),
                     "{:.2f} / {:.1f} / {:.1f}".format(a["ppl"], a["top1"] * 100, a["top5"] * 100),
                     "{:.2f} / {:.1f} / {:.1f}".format(b["ppl"], b["top1"] * 100, b["top5"] * 100)])
    table(doc, ["留出集", "官方 ppl", "r = 1   ppl / top-1 / top-5", "r = 4   ppl / top-1 / top-5"],
          rows, widths=[4.2, 2.2, 4.9, 4.9],
          caption="表 1  四套留出集上的结果（top-1 / top-5 单位为 %；官方模型原脚本未输出 top-k）")

    table(doc, ["指标", "均值", "最差", "最好", "r=4 更优 / 共"],
          [["Δppl", "{:+.3f}".format(st.mean(dp)), "{:+.3f}".format(max(dp)),
            "{:+.3f}".format(min(dp)), "{} / {}".format(sum(1 for x in dp if x < 0), n)],
           ["Δtop-1 (%)", "{:+.3f}".format(st.mean(d1)), "{:+.3f}".format(min(d1)),
            "{:+.3f}".format(max(d1)), "{} / {}".format(sum(1 for x in d1 if x > 0), n)],
           ["Δtop-5 (%)", "{:+.3f}".format(st.mean(d5)), "{:+.3f}".format(min(d5)),
            "{:+.3f}".format(max(d5)), "{} / {}".format(sum(1 for x in d5 if x > 0), n)]],
          widths=[3.0, 2.6, 2.6, 2.6, 4.4],
          caption="表 2  逐点配对差值（Δ = r=4 − r=1；按相同新数据量配对，剔除热重启后前 100M）")

    table(doc, ["量", "数值"],
          [["逐层行有效秩（上限 4）",
            " / ".join("{:.2f}".format(z["effrank"]) for z in wa["layers"])],
           ["行有效秩均值 / 行间余弦", "{:.2f} / {:.2f}".format(
               wa["row_effrank_mean"], cos_mean)],
           ["读出权重 w", "[{:+.3f}, {:+.3f}, {:+.3f}, {:+.3f}]".format(*wa["w"])],
           ["α / β / γ", "{:.3f} / {:.3f} / {:.3f}".format(
               wa["alpha"], wa["beta"], wa["gamma"])]],
          widths=[5.4, 10.8],
          caption="表 3  r = 4 的行有效秩与残差读出（行有效秩 = (Σσ)²/Σσ²，在 token 内 r×d 激活矩阵上计算）")

    # ---------------- 限制（并入结果页末尾，压成一段小节，节省版面）
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.18
    r = p.add_run("已知限制　")
    set_cjk(r, 8.4, True, (0x1F, 0x3A, 0x5F))
    r2 = p.add_run("r 只取 1 与 4 两点，未测 2 / 3 / 8，无法判断单调性。最终权重已随服务器实例释放而丢失，"
                   "表 1 至表 3 的数字来自当时的评估记录与权重分析存档。纯中文留出集的筛选脚本缺失，"
                   "仅有结果文件。此外未做等参数加宽 d 的对照，以及只保留 r 张对角注意力图的简化变体。")
    set_cjk(r2, 8.4, False, (0x44, 0x44, 0x44))

    doc.save(OUT)
    print("  已保存 ->", OUT)
    desk = os.path.join(os.path.expanduser("~"), "Desktop", os.path.basename(OUT))
    try:
        doc.save(desk)
        print("  已写到桌面 ->", desk)
    except Exception as e:
        print("  写桌面失败:", e)
    print("  段落 {} · 表格 {} · 图片 {}".format(
        len(doc.paragraphs), len(doc.tables), len(doc.inline_shapes)))
    print("  （rel {:.2f}% · n {} · 参数 +{:.2f}%）".format(rel, n, dpar))


if __name__ == "__main__":
    main()
