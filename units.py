from docx import Document
p=r"C:\Users\34318\Desktop\实验二_高频谐振功率放大器仿真实验_报告.docx"
d=Document(p)
for ti in range(1,6):
    t=d.tables[ti]
    print("=== table",ti)
    for r in t.rows:
        print("   ", [repr(c.text) for c in r.cells[:-1]])
