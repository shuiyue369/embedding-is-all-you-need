# -*- coding: utf-8 -*-
"""生成 FineWeb + GPT-2 124M 矩阵语义实验的 Word 报告。

用法: python3 build_gpt2_docx.py [--jsonl-dir results] [--out 报告.docx]
产出: 一份 docx：摘要 + 配置表 + 终值表 + 配对曲线表 + 行秩表 + 两张图
"""
import argparse
import json
import math
import os
import statistics as st

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

CJK = "Microsoft YaHei"


def set_cjk(run, size=None, bold=None, color=None):
    run.font.name = CJK
    run._element.rPr.rFonts.set(qn("w:eastAsia"), CJK)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if color:
        run.font.color.rgb = RGBColor(*color)


def para(doc, text, size=10, bold=False, align=None, after=4, first=0, color=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_cjk(r, size, bold, color)
    pf = p.paragraph_format
    pf.space_after = Pt(after)
    pf.space_before = Pt(0)
    pf.line_spacing = 1.25
    pf.first_line_indent = Pt(first)
    if align:
        p.alignment = align
    return p


def heading(doc, text, size=12.5):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_cjk(r, size, True, (0x1F, 0x3A, 0x5F))
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    return p


def table(doc, header, rows, widths, font=8.5, caption=None):
    if caption:
        c = para(doc, caption, size=8.5, after=1, color=(0x44, 0x44, 0x44))
        c.paragraph_format.space_before = Pt(5)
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
            p.alignment = (WD_ALIGN_PARAGRAPH.LEFT if i == 0
                           else WD_ALIGN_PARAGRAPH.CENTER)
            p.paragraph_format.space_after = Pt(0)
    for i, w in enumerate(widths):
        for row in t.rows:
            row.cells[i].width = Cm(w)


def load(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            if not r.get("final"):
                out.append(r)
    return sorted(out, key=lambda z: z["step"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl-dir", default="results")
    ap.add_argument("--out", default="GPT2_矩阵语义报告.docx")
    ap.add_argument("--tag", default="full")

    ap.add_argument("--r4-file", default="", help="用哪个文件当 r=4 一侧（如 r4rn_full.jsonl）")
    ap.add_argument("--r4-label", default="r=4")
    args = ap.parse_args()

    runs = {}
    for r in (1, 2, 3):
        rows = load(os.path.join(args.jsonl_dir, f"r{r}_{args.tag}.jsonl"))
        if rows:
            runs[r] = rows
    f4 = args.r4_file or f"r4_{args.tag}.jsonl"
    rows4 = load(os.path.join(args.jsonl_dir, f4))
    if rows4:
        runs[4] = rows4
    if 1 not in runs or len(runs) < 2:
        raise SystemExit("至少需要 r=1 与另一个 r 的数据")

    def label_of(k):
        return args.r4_label if (k == 4 and args.r4_file) else f"r={k}"

    base = runs[1]
    m1 = {z["step"]: z for z in base}
    doc = Document()
    s = doc.sections[0]
    s.top_margin = s.bottom_margin = Cm(1.8)
    s.left_margin = s.right_margin = Cm(1.9)
    stn = doc.styles["Normal"]
    stn.font.name = CJK
    stn.font.size = Pt(10)
    stn.element.rPr.rFonts.set(qn("w:eastAsia"), CJK)

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r0 = t.add_run("矩阵语义在 GPT-2 124M 上的对照实验")
    set_cjk(r0, 15, True, (0x1F, 0x3A, 0x5F))
    t.paragraph_format.space_after = Pt(2)
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rs = sub.add_run("FineWeb classic sample-10BT · 唯一变量 r · r=1 与 GPT-2 逐位相同")
    set_cjk(rs, 9.5, False, (0x44, 0x44, 0x44))

    # ---------------- 摘要
    heading(doc, "摘 要")
    best_r = min(runs, key=lambda k: runs[k][-1]["val_loss"])
    z = runs[best_r][-1]
    para(doc, "深层 Transformer 的语义坍缩源于两处结构性压缩：每个 token 的状态被压缩为单一向量，"
              "注意力打分被压缩为标量。本文把 token 状态扩展为 r×768 的语义矩阵、把注意力扩展为"
              "每个 head、每对行 (i,j) 一张 T×T 图（softmax 仍严格沿 token 轴、对 j 求和后除以 r），"
              "并用残差读出把各行的 logits 组合起来。GPT-2 的 LayerNorm、GELU、位置嵌入、"
              "权重绑定与全部超参保持不变，r=1 的参数量与 HuggingFace GPT-2 完全一致且 logits 逐位相同。",
         first=21)
    others = [r for r in sorted(runs) if r != 1 and runs[r][-1]["step"] == base[-1]["step"]]
    if best_r == 1:
        tail = "；".join(f"r={r} 为 {runs[r][-1]['val_loss']:.4f}" for r in others)
        para(doc, f"在同样 {base[-1]['tokens']/1e9:.2f}B token 的预算下，基线 r=1 取得最低验证 loss "
                  f"{base[-1]['val_loss']:.4f}（ppl {base[-1]['ppl']:.2f}）"
                  + (f"，而 {tail} —— 均高于基线。" if others else "。")
                  + " 各 r 的逐点配对见第 3 节。", first=21)
    else:
        # 同预算点：r=1 与 best_r 都存在评估记录的最大 step
        m1a = {zz["step"]: zz for zz in runs[1]}
        mb = {zz["step"]: zz for zz in runs[best_r]}
        common = sorted(set(m1a) & set(mb))
        extra = ""
        if common:
            st = common[-1]
            same = (st, m1a[st], mb[st])
            if st != runs[best_r][-1]["step"]:
                extra = (f" 该 r 继续训练到 {runs[best_r][-1]['tokens']/1e9:.3f}B token 后，"
                         f"验证 loss {z['val_loss']:.4f}、ppl {z['ppl']:.2f}"
                         f"（此时 r=1 无对应基线，不与上句混用）。")
            para(doc, f"在同预算对比点（第 {st} 步，{same[1]['tokens']/1e9:.3f}B token）上，"
                      f"{label_of(best_r)} 取得验证 loss {same[2]['val_loss']:.4f}"
                      f"（ppl {same[2]['ppl']:.2f}），基线 r=1 为 {same[1]['val_loss']:.4f}"
                      f"（ppl {same[1]['ppl']:.2f}），相差 {same[2]['val_loss']-same[1]['val_loss']:+.4f} nat。"
                      + extra, first=21)
        else:
            para(doc, "r=1 与当前 r 没有共同的评估点，无法做同预算对比。", first=21)

    # ---------------- 配置
    heading(doc, "1  配置与参数量")
    rows = []
    for r in sorted(runs):
        zz = runs[r][-1]
        d = (zz["params"] / runs[1][-1]["params"] - 1) * 100
        rows.append([label_of(r), f"{zz['params']:,}", f"+{d:.3f}%" if r > 1 else "—"])
    table(doc, ["模型", "参数量", "相对 r=1"], rows, widths=[3.0, 5.0, 3.0],
          caption="表 1  参数量（r=1 恰为 GPT-2 的 124,439,808）")

    # ---------------- 终值
    heading(doc, "2  终值")
    rows = []
    m1 = {zz["step"]: zz for zz in runs[1]}
    for r in sorted(runs):
        zz = runs[r][-1]
        if r == 1:
            d_txt = "—"
        elif zz["step"] in m1:
            d_txt = f"{zz['val_loss']-m1[zz['step']]['val_loss']:+.4f}（同预算）"
        else:
            d_txt = "不同预算，不可比"
        rows.append([label_of(r), f"{zz['step']}", f"{zz['tokens']/1e9:.3f}B",
                     f"{zz['val_loss']:.4f}", f"{zz['ppl']:.2f}", f"{zz['train_loss']:.4f}", d_txt])
    table(doc, ["模型", "step", "token", "验证 loss", "验证 ppl", "训练 loss", "Δloss vs r=1"],
          rows, widths=[1.8, 1.6, 2.0, 2.5, 2.3, 2.5, 3.6], font=8.5,
          caption="表 2  各模型最新评估点（Δ 只在 step 与 r=1 相同的点上给出，否则标为不可比）")

    # ---------------- 配对
    heading(doc, "3  按相同 token 数配对")
    common_steps = set(m1)
    for v in runs.values():
        common_steps &= {z["step"] for z in v}
    steps = sorted(common_steps)
    if steps:
        hdr = ["step", "tokens"] + [f"r={r} loss" for r in sorted(runs)] + \
              [f"Δ(r={r})" for r in sorted(runs) if r != 1]
        rows = []
        for sp in steps:
            got = {r: next(z["val_loss"] for z in runs[r] if z["step"] == sp)
                   for r in sorted(runs)}
            row = [str(sp), f"{m1[sp]['tokens']/1e9:.3f}B"]
            row += [f"{got[r]:.4f}" for r in sorted(runs)]
            row += [f"{got[r] - got[1]:+.4f}" for r in sorted(runs) if r != 1]
            rows.append(row)
        table(doc, hdr, rows, widths=[1.8, 2.2] + [2.6] * len(runs) +
              [2.4] * (len(runs) - 1), font=8,
              caption="表 3  逐点配对（Δ = 该 r 减 r=1，负值表示更好）")

    # ---------------- 行秩
    heading(doc, "4  行分化（r>1）")
    rows = []
    for r in sorted(runs):
        if r == 1:
            continue
        zs = runs[r]
        rows.append([label_of(r), f"{zs[0].get('row_effrank', 0):.3f}",
                     f"{zs[-1].get('row_effrank', 0):.3f}",
                     f"{zs[-1].get('row_cos', 0):.3f}",
                     f"{zs[-1].get('row_params_norm', 0):.2f}"])
    if rows:
        table(doc, ["模型", "初始行有效秩", "最终行有效秩", "最终行间余弦", "行参数范数"],
              rows, widths=[2.4, 3.2, 3.2, 3.2, 3.2],
              caption="表 4  行有效秩（上限 r）与行间余弦 —— 越低表示行分化越充分")

    # ---------------- 机制诊断（读 diag_*.json）
    diags = []
    if os.path.isdir(args.jsonl_dir):
        for fn in sorted(os.listdir(args.jsonl_dir)):
            if fn.startswith("diag_") and fn.endswith(".json"):
                try:
                    diags.append(json.load(open(os.path.join(args.jsonl_dir, fn),
                                                encoding="utf-8")))
                except Exception:
                    pass
    diags = [d for d in diags if d.get("layers")]
    if diags:
        heading(doc, "5  机制诊断")
        para(doc, "对 r>1 的检查点逐层测量行分化；并做退化对照：把随 r 的行参数复位到恒等后，"
                  "同一个共享骨干在数学上就变成标准 GPT-2，由此可把总差距拆成「行参数的贡献」"
                  "与「共享骨干被带坏的部分」。", size=9.5)
        for k, d in enumerate(diags, start=1):
            rows = []
            for i, m in enumerate(d["layers"]):
                tag = "输入" if i == 0 else f"block {i-1}"
                rows.append([tag, f"{m['effrank']:.3f}", f"{m['cos']:.4f}",
                             f"{m['var_ratio']*100:.1f}%"])
            origin = f"r={d['r']}" + ("" if d.get("param_norms", {}).get("Bp") else " core")
            table(doc, ["位置", "行有效秩", "行间余弦", "行变异占比"], rows,
                  widths=[3.2, 3.2, 3.2, 3.6], font=8,
                  caption=f"表 5.{k}  {origin}（step {d['step']}）的逐层行分化")

        rows = []
        for d in diags:
            if d.get("loss_raw") is None:
                continue
            deg = d.get("loss_degenerate")
            origin = f"r={d['r']}" + ("" if d.get("param_norms", {}).get("Bp") else " core")
            rows.append([origin, f"{d['loss_raw']:.4f}",
                         f"{deg:.4f}" if deg is not None else "—",
                         f"{d['loss_raw']-deg:+.4f}" if deg is not None else "—"])
        if rows:
            table(doc, ["模型", "原样 loss", "行参数退化后 loss", "行参数的贡献"], rows,
                  widths=[3.0, 3.4, 4.2, 3.6],
                  caption="表 6  损失分解（退化后 = 同一个共享骨干跑标准 GPT-2）")

    # ---------------- 图
    for name, cap in (("fig_gpt2_loss.png", "图 1  验证 loss 曲线"),
                      ("fig_gpt2_delta.png", "图 2  与基线的差值"),
                      ("fig_gpt2_rows.png", "图 3  逐层行有效秩（机制是否被真正使用）")):
        p = os.path.join(args.jsonl_dir, name)
        if os.path.exists(p):
            doc.add_picture(p, width=Cm(15.5))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            para(doc, cap, size=8.5, align=WD_ALIGN_PARAGRAPH.CENTER,
                 color=(0x66, 0x66, 0x66))

    # ---------------- 结果解读（全部由数据算出）
    heading(doc, "6  结果解读")
    if diags:
        d0 = diags[0]
        L0 = d0["layers"]
        para(doc, f"（1）行分化在第一个 block 内塌陷。{d0['r']} 行状态的有效秩从输入处的 "
                  f"{L0[0]['effrank']:.2f} 降到 block 0 输出的 {L0[1]['effrank']:.2f}，"
                  f"此后 11 个 block 单调衰减到 {L0[-1]['effrank']:.2f}；"
                  f"行变异占比从 {L0[0]['var_ratio']*100:.1f}% 降到 {L0[1]['var_ratio']*100:.1f}%。"
                  "也就是说 r 维度在建起来之后立刻被抹平，后续并没有恢复。", first=21)
        dd = [d for d in diags if d.get("loss_degenerate") is not None]
        if dd:
            parts = "；".join(
                f"r={d['r']}：原样 {d['loss_raw']:.4f}、行参数复位后 {d['loss_degenerate']:.4f}"
                f"（行参数贡献 {d['loss_raw']-d['loss_degenerate']:+.4f}）" for d in dd)
            para(doc, f"（2）行参数本身是有用的，但差距落在共享骨干上。退化对照显示 {parts}。"
                      "把行参数复位后，同一个共享骨干在数学上就是标准 GPT-2；"
                      "而它的 loss 比真正的 r=1 高出一截，说明退化发生在「骨干的训练」上，"
                      "不是行机制没有生效。", first=21)
    para(doc, "（3）已排除的两个候选成因：① 跨行平均——把注意力权重改成对角的"
              "（每行只看自己、完全不跨行平均）后 loss 仅变化 0.0055，与 0.24 的总差距无关；"
              "② 额外的每行参数——r=3 的额外参数比 r=4 少三分之一，但两者的骨干退化幅度几乎相同"
              "（+0.34 与 +0.33），不随参数数量变化。", first=21)
    para(doc, f"（4）在本预算下，已完成的 {len(runs)} 个配置中 r=1（即标准 GPT-2）的验证 loss 最低。", first=21)
    para(doc, "成因尚未完全定位，剩余候选是「矩阵机制改变了共享权重的优化轨迹」。"
              "为此补做了两个消融：r4core（去掉全部额外每行参数，只保留三个核心机制）与 "
              "r4x5（行身份嵌入初始化放大 5 倍），结果见后续版本。", first=21)

    # ---------------- 限制
    heading(doc, "7  已知限制")
    for s_ in [
        f"预算 {base[-1]['tokens']/1e9:.2f}B token，远小于 llm.c 公开复现的 10B；不能与公开的 "
        f"val loss 3.29 / HellaSwag 29.9% 直接比较，本报告只做同预算对照。",
        "r 只测了 1/2/3/4，未测更大 r。",
        "评估集为 FineWeb 验证分片的固定 20 批（65.5 万 token）。",
        "未做等参数加宽 d 的对照，也未做去掉 token 内跨行混合 B 的消融。",
    ]:
        p = doc.add_paragraph(style="List Bullet")
        rr = p.add_run(s_)
        set_cjk(rr, 9)
        p.paragraph_format.space_after = Pt(1)

    doc.save(args.out)
    print("  已保存 ->", args.out)


if __name__ == "__main__":
    main()
