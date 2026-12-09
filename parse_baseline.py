# -*- coding: utf-8 -*-
"""Align the r2cos baseline eval curve to token counts."""
import re

TOK_PER_STEP = 524288
rows = []
last_step = None
with open("/root/exp/logs/r2cos.log", encoding="utf-8", errors="ignore") as f:
    for line in f:
        m = re.search(r"step\s+(\d+)/19080", line)
        if m:
            last_step = int(m.group(1))
        m = re.search(r"\[eval\] val ([0-9.]+)\s+ppl ([0-9.]+)", line)
        if m and last_step is not None:
            rows.append((last_step, last_step * TOK_PER_STEP / 1e9, float(m.group(1))))

# keep only monotonically increasing steps (dedupe restarts)
seen = set()
clean = []
for s, t, v in rows:
    if s in seen:
        continue
    seen.add(s)
    clean.append((s, t, v))
print("evals:", len(clean), "| first", clean[0], "| last", clean[-1])
for target in (0.1, 0.2, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0):
    best = min(clean, key=lambda r: abs(r[1] - target))
    print("  %.1fB tok -> step %6d  val %.4f" % (best[1], best[0], best[2]))
