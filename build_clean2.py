# -*- coding: utf-8 -*-
"""Clean lab report v2: waveform is a column inside each test table."""
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

DOC = "实验二_高频谐振功率放大器仿真实验_报告.docx"
CN, HEI, EN = "宋体", "黑体", "Times New Roman"


def run_font(run, cn=CN, en=EN, size=12, bold=False):
    run.font.name = en
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    rf.set(qn("w:ascii"), en)
    rf.set(qn("w:hAnsi"), en)
    rf.set(qn("w:eastAsia"), cn)
    run.font.size = Pt(size)
    run.bold = bold


def body(text, indent=True, before=0, after=4, size=12):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    if indent:
        pf.first_line_indent = Pt(size * 2)
    r = p.add_run(text)
    run_font(r, size=size)
    return p


def h1(text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(12)
    pf.space_after = Pt(6)
    pf.line_spacing = 1.3
    pf.keep_with_next = True
    r = p.add_run(text)
    run_font(r, cn=HEI, size=14, bold=True)


def h2(text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(8)
    pf.space_after = Pt(4)
    pf.line_spacing = 1.4
    pf.keep_with_next = True
    r = p.add_run(text)
    run_font(r, cn=HEI, size=12, bold=True)


def caption(text, before=4, after=6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    run_font(r, size=10.5, bold=True)


def cell_text(c, text, bold=False, size=9):
    c.text = ""
    p = c.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(text)
    run_font(r, size=size, bold=bold)


def row_height(row, cm):
    trPr = row._tr.get_or_add_trPr()
    trH = OxmlElement("w:trHeight")
    trH.set(qn("w:val"), str(int(cm * 567)))
    trH.set(qn("w:hRule"), "atLeast")
    trPr.append(trH)


def test_table(headers, first_col, widths, row_h):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)

    for i, hd in enumerate(headers):
        cell_text(t.rows[0].cells[i], hd, bold=True)
    row_height(t.rows[0], 0.75)

    for v in first_col:
        r = t.add_row()
        cell_text(r.cells[0], v)
        for i in range(1, len(headers)):
            cell_text(r.cells[i], "")
        row_height(r, row_h)

    for i, w in enumerate(widths):
        t.columns[i].width = Cm(w)
    for ri, r in enumerate(t.rows):
        for i, w in enumerate(widths):
            r.cells[i].width = Cm(w)
        trPr = r._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if ri < len(t.rows) - 1:
            for c in r.cells:
                for pp in c.paragraphs:
                    pp.paragraph_format.keep_with_next = True

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(0)
    sp.paragraph_format.line_spacing = 1.0


def wave_grid(cap, cell_w, cell_h):
    t = doc.add_table(rows=1, cols=2)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    for r in t.rows:
        row_height(r, cell_h)
        trPr = r._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        for c in r.cells:
            c.text = ""
            pp = c.paragraphs[0]
            pp.paragraph_format.space_before = Pt(0)
            pp.paragraph_format.space_after = Pt(0)
            pp.paragraph_format.line_spacing = 1.0
    for i in range(2):
        t.columns[i].width = Cm(cell_w)
    for r in t.rows:
        for c in r.cells:
            c.width = Cm(cell_w)
    caption(cap, before=4, after=8)


doc = Document()
sec = doc.sections[0]
sec.page_width = Cm(21.0)
sec.page_height = Cm(29.7)
sec.left_margin = Cm(2.6)
sec.right_margin = Cm(2.6)
sec.top_margin = Cm(2.4)
sec.bottom_margin = Cm(2.4)

style = doc.styles["Normal"]
style.font.name = EN
style.font.size = Pt(12)
style.element.rPr.rFonts.set(qn("w:eastAsia"), CN)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(4)
p.paragraph_format.space_after = Pt(4)
r = p.add_run("实验二　高频谐振功率放大器仿真实验")
run_font(r, cn=HEI, size=18, bold=True)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(10)
r = p.add_run("专业班级：　　　　　　　姓名：　　　　　　　学号：　　　　　　　日期：　　　　　　")
run_font(r, size=10.5)

h1("一、实验目的")
body("1、进一步熟悉 Multisim13 软件的应用；")
body("2、利用仿真仪器测量高频谐振功放的主要性能；")
body("3、熟悉高频谐振功放的工作特点及调整方法。")

h1("二、实验内容及要求")

h2("1、创建仿真实验电路")
body("在 Multisim13 电路窗口中，创建图 2-7 所示的高频谐振功率放大器仿真电路，其中晶体管 Q1 选用理想的 NPN 型晶体管，"
     "点击 Place Component，在 Master Database 中选择 Transistors，在第二项 TRANSISTORS_VIRTUAL 中选择 BJT_NPN 型器件。")

h2("2、输入与输出信号之间的线性关系")
body("运行图 2-7 所示的高频功率放大器的基本仿真电路，用示波器观察并记录输入与输出信号的波形，并对结果进行分析。")
wave_grid("图 1　输入与输出信号波形", cell_w=7.3, cell_h=3.0)

h2("3、高频功率放大器调谐特性的仿真")
body("高频功放的外部电流 Ic0、Ic1 和电压 Uc 等随着回路电容的变化特性称为调谐特性。改变基本仿真电路中的回路电容，"
     "使其变为可调电容，如图 2-8 所示。观察并记录万用表的电流值随着电容 C1 的变化情况，以及示波器的输入输出波形"
     "随着 C1 的变化情况，填入自行设计的表格中，并对结果进行分析。")
caption("表 1　调谐特性测试数据")
test_table(["C1 / pF", "Ic0 / mA", "Ic1 / mA", "输出波形"],
           ["100", "150", "170", "190", "200", "210", "230", "250", "350"],
           [2.8, 2.9, 2.9, 7.2], row_h=1.85)

h2("4、高频功率放大器负载特性的仿真")
body("高频功放的负载特性是指只改变负载电阻 R1，放大器的工作状态以及 Ic0、Ic1 和电压 Uc 等的变化特性。"
     "改变基本仿真电路中的回路电阻，使其变为可调电阻，如图 2-9 所示。观察并记录万用表的电压值随着电阻 R1 的变化情况，"
     "以及示波器的输入输出波形随着 R1 的变化情况，填入自行设计的表格中，并对结果进行分析。")
caption("表 2　负载特性测试数据")
test_table(["R1 / kΩ", "工作状态", "Ic0 / mA", "Ic1 / mA", "输出波形"],
           ["0.2", "0.5", "1", "2", "3", "5", "10", "30", "50"],
           [2.2, 2.4, 2.4, 2.4, 6.4], row_h=1.85)

h2("5、高频功率放大器振幅特性的仿真")
body("高频功放的振幅特性是指只改变激励信号幅度时，放大器的工作状态以及 Ic0、Ic1 和电压 Uc 等的变化特性。"
     "更改电路仿真图，如图 2-10 所示。改变激励电压 V1 的幅度，由 0.5V 逐渐增大到 1.4V，观察并记录万用表的电流值"
     "随着激励电压 V1 幅度的变化情况，以及示波器的输入输出波形随着 V1 幅度的变化情况，填入自行设计的表格中，并对结果进行分析。")
caption("表 3　振幅特性测试数据")
test_table(["V1 / V", "Ic0 / mA", "Ic1 / mA", "输出波形"],
           ["0.2", "0.5", "0.6", "0.7", "0.8", "1.0", "1.2", "1.4", "2.0"],
           [2.4, 2.6, 2.6, 8.2], row_h=1.85)

h2("6、高频功率放大器调制特性的仿真")
body("（1）集电极调制特性", indent=False, before=2)
body("高频功放的集电极调制特性是指只改变电源电压 Ucc 时，放大器的工作状态以及 Ic0、Ic1 和电压 Uc 等的变化特性。"
     "更改电路仿真图，如图 2-11 所示。由小到大改变电源电压 V3，观察并记录万用表的电压值随着 V3 的变化情况，"
     "以及示波器的输出波形随着 V3 的变化情况，填入自行设计的表格中，并对结果进行分析。")
caption("表 4　集电极调制特性测试数据")
test_table(["V3 / V", "Ic0 / mA", "Ic1 / mA", "输出波形"],
           ["3", "6", "8", "10", "12", "14", "16", "20"],
           [2.4, 2.6, 2.6, 8.2], row_h=1.85)

body("（2）基极调制特性", indent=False, before=6)
body("高频功放的基极调制特性是指只改变电源电压 UBB 时，放大器的工作状态以及 Ic0、Ic1 和电压 Uc 等的变化特性。"
     "仿真电路与集电极调制电路相同，如图 2-11 所示。由小到大改变电源电压 V2，观察并记录万用表的电压值随着 V2 的变化情况，"
     "以及示波器的输出波形随着 V2 的变化情况，填入自行设计的表格中，并对结果进行分析。")
caption("表 5　基极调制特性测试数据")
test_table(["V2 / V", "Ic0 / mA", "Ic1 / mA", "输出波形"],
           ["0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6"],
           [2.4, 2.6, 2.6, 8.2], row_h=1.85)

h1("三、仿真实验小结")
body("1、对电路进行调谐时，用示波器观察输出端的电压波形或者用电流表观察集电极电流的大小，在什么情况下意味着电路谐振？",
     after=10)
body("2、整理各种数据表格，画出相应的曲线，并得到相应的结论。", after=10)
body("3、结合仿真结果，对高频功率放大器的外部特性进行总结。", after=10)

footer_p = sec.footer.paragraphs[0]
footer_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r1 = footer_p.add_run("- ")
run_font(r1, size=9)
fld_begin = OxmlElement("w:fldChar"); fld_begin.set(qn("w:fldCharType"), "begin")
instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve"); instr.text = " PAGE "
fld_sep = OxmlElement("w:fldChar"); fld_sep.set(qn("w:fldCharType"), "separate")
t_el = OxmlElement("w:t"); t_el.text = "1"
fld_end = OxmlElement("w:fldChar"); fld_end.set(qn("w:fldCharType"), "end")
for el in (fld_begin, instr, fld_sep, t_el, fld_end):
    re_ = OxmlElement("w:r"); re_.append(el); footer_p._p.append(re_)
r2 = footer_p.add_run(" -")
run_font(r2, size=9)

doc.save(DOC)
print("saved", DOC)
