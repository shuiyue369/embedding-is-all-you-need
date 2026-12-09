# -*- coding: utf-8 -*-
"""校验 docx：没有残留的 markdown 标记，内容非空。"""
import os
import sys

from docx import Document

p = sys.argv[1]
d = Document(p)
txt = [x.text for x in d.paragraphs]
for t in d.tables:
    for row in t.rows:
        for c in row.cells:
            txt.append(c.text)

bad = [s for s in txt if "**" in s]
tick = [s for s in txt if "`" in s]
print("  未解析 ** 的段落:", len(bad))
for s in bad[:6]:
    print("    ", s[:90])
print("  未解析反引号:", len(tick))
for s in tick[:6]:
    print("    ", s[:90])
print("  段落 %d · 表格 %d · 图片 %d" % (len(d.paragraphs), len(d.tables), len(d.inline_shapes)))
print("  文件大小 %.1f KB" % (os.path.getsize(p) / 1024))
