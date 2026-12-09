# -*- coding: utf-8 -*-
"""把预实验报告转成 HTML（图片内嵌 base64），再用 Edge headless 打印成 PDF"""
import base64
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
MD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "报告_稀疏宽度预实验.md")
HTML = os.path.splitext(MD)[0] + "_tmp.html"
PDF = os.path.splitext(MD)[0] + ".pdf"


def img_b64(name):
    p = os.path.join(HERE, name)
    with open(p, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode()


GREEK = {"alpha":"alpha","beta":"beta","gamma":"gamma","sigma":"sigma","mu":"mu","lambda":"lambda","theta":"theta","phi":"phi","psi":"psi","Delta":"Delta","Sigma":"Sigma","Phi":"Phi","Psi":"Psi","Omega":"Omega","epsilon":"epsilon","tau":"tau","eta":"eta","rho":"rho","omega":"omega"}
SUB = {"0":"0","1":"1","2":"2","3":"3","4":"4","5":"5","6":"6","7":"7","8":"8","9":"9",
       "a":"a","b":"b","c":"c","d":"d","e":"e","f":"f","g":"g","h":"h","i":"i","j":"j",
       "k":"k","l":"l","m":"m","n":"n","o":"o","p":"p","q":"q","r":"r","s":"s","t":"t",
       "u":"u","v":"v","w":"w","x":"x","y":"y","z":"z","+":"+","-":"-","(":"(",")":")"}


def mathify(s):
    """把 $...$ 里的 LaTeX 转成可读文本（尽力而为，不追求完美排版）"""
    import re
    def conv(m):
        t = m.group(1)
        t = re.sub(r"\\mathbb\{R\}", "R", t)
        t = re.sub(r"\\text\{([^}]*)\}", r"\1", t)
        t = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", t)
        t = re.sub(r"\\emph\{([^}]*)\}", r"\1", t)
        t = re.sub(r"\\textbf\{([^}]*)\}", r"\1", t)
        t = t.replace("\\cdot", "·").replace("\\times", "×").replace("\\to", "→")
        t = t.replace("\\pm", "±").replace("\\approx", "≈").replace("\\le", "≤").replace("\\ge", "≥")
        t = t.replace("\\ln", "ln").replace("\\log", "log").replace("\\sum", "Σ").replace("\\in", "∈")
        t = t.replace("\\dots", "…").replace("\\ldots", "…").replace("\\quad", "  ")
        t = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", t)
        t = re.sub(r"\^\{?2\}?", "²", t)
        t = re.sub(r"\^\{?3\}?", "³", t)
        t = re.sub(r"\^\{?\\top\}?", "ᵀ", t)
        t = re.sub(r"_\{([^}]*)\}", lambda mm: "".join(SUB.get(c, c) for c in mm.group(1)), t)
        t = re.sub(r"_([A-Za-z0-9])", lambda mm: SUB.get(mm.group(1), mm.group(1)), t)
        t = re.sub(r"\\[a-zA-Z]+", "", t)
        t = t.replace("{", "").replace("}", "").replace("\\", "")
        return f'<span class="math">{t}</span>'
    return re.sub(r"\$([^$]+)\$", conv, s)

def esc(s):
    return (s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def inline(s):
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"`(.+?)`", r"<code>\1</code>", s)
    s = mathify(s)
    return s


lines = open(MD, encoding="utf-8").read().split("\n")
out, in_table, in_code, in_list = [], False, False, False
i = 0
while i < len(lines):
    ln = lines[i]
    if ln.strip().startswith("```"):
        if in_code:
            out.append("</pre>")
            in_code = False
        else:
            out.append("<pre>")
            in_code = True
        i += 1
        continue
    if in_code:
        out.append(esc(ln))
        i += 1
        continue

    m = re.match(r"^!\[(.*?)\]\((.*?)\)", ln.strip())
    if m:
        out.append(f'<div class="fig"><img src="{img_b64(m.group(2))}">'
                   f'<div class="cap">{esc(m.group(1))}</div></div>')
        i += 1
        continue

    if ln.strip().startswith("|"):
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
            i += 1
            continue
        if not in_table:
            out.append("<table>")
            in_table = True
            out.append("<tr>" + "".join(f"<th>{inline(c)}</th>" for c in cells) + "</tr>")
        else:
            out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells) + "</tr>")
        i += 1
        continue
    elif in_table:
        out.append("</table>")
        in_table = False

    if re.match(r"^[-*]\s+", ln.strip()):
        if not in_list:
            out.append("<ul>")
            in_list = True
        out.append(f"<li>{inline(re.sub(r'^[-*]\s+', '', ln.strip()))}</li>")
        i += 1
        continue
    elif in_list:
        out.append("</ul>")
        in_list = False

    if ln.startswith("### "):
        out.append(f"<h3>{inline(ln[4:])}</h3>")
    elif ln.startswith("## "):
        out.append(f"<h2>{inline(ln[3:])}</h2>")
    elif ln.startswith("# "):
        out.append(f"<h1>{inline(ln[2:])}</h1>")
    elif ln.strip() == "---":
        out.append("<hr>")
    elif ln.strip().startswith("> "):
        out.append(f"<blockquote>{inline(ln.strip()[2:])}</blockquote>")
    elif ln.strip() == "":
        out.append("")
    else:
        out.append(f"<p>{inline(ln)}</p>")
    i += 1
if in_table:
    out.append("</table>")
if in_list:
    out.append("</ul>")
if in_code:
    out.append("</pre>")

html = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
@page {{ size: A4; margin: 18mm 16mm; }}
body {{ font-family: "Microsoft YaHei", "SimSun", sans-serif; font-size: 10.5pt;
        line-height: 1.65; color: #1a1a1a; }}
h1 {{ font-size: 20pt; text-align: center; margin: 0 0 6pt; }}
h2 {{ font-size: 14pt; border-left: 4px solid #2c5f9e; padding-left: 8px;
      margin: 18pt 0 8pt; color: #1b3c66; page-break-after: avoid; }}
h3 {{ font-size: 12pt; margin: 12pt 0 6pt; color: #2c5f9e; page-break-after: avoid; }}
p {{ margin: 5pt 0; text-align: justify; }}
table {{ border-collapse: collapse; width: 100%; margin: 8pt 0; font-size: 9.5pt;
         page-break-inside: avoid; }}
th, td {{ border: 0.5pt solid #999; padding: 4pt 6pt; }}
th {{ background: #eef3f9; font-weight: bold; }}
tr:nth-child(even) td {{ background: #fafbfd; }}
pre {{ background: #f6f8fa; border: 0.5pt solid #ddd; padding: 8pt; font-size: 9pt;
       font-family: "Consolas", monospace; line-height: 1.45; overflow-x: auto; }}
.math {{ font-family: 'Cambria Math','Times New Roman',serif; }}\ncode {{ background: #f0f2f5; padding: 1pt 3pt; font-family: "Consolas", monospace;
        font-size: 9.5pt; }}
blockquote {{ border-left: 3px solid #bbb; margin: 6pt 0; padding: 4pt 10pt;
              color: #555; background: #fafafa; }}
hr {{ border: none; border-top: 0.5pt solid #ccc; margin: 14pt 0; }}
ul {{ margin: 5pt 0 5pt 18pt; }}
li {{ margin: 3pt 0; }}
.fig {{ text-align: center; margin: 10pt 0; page-break-inside: avoid; }}
.fig img {{ max-width: 100%; }}
.cap {{ font-size: 9pt; color: #666; margin-top: 4pt; }}
</style></head><body>
{chr(10).join(out)}
</body></html>"""

open(HTML, "w", encoding="utf-8").write(html)
print(f"  HTML 已生成 {HTML}")

edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
cmd = [edge, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
       f"--print-to-pdf={PDF}", "file:///" + HTML.replace("\\", "/")]
r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
print(f"  Edge 返回码 {r.returncode}")
if os.path.exists(PDF):
    print(f"  PDF 已生成  {PDF}  {os.path.getsize(PDF)/1024:.0f} KB")
else:
    print("  PDF 未生成", r.stderr[-400:])
