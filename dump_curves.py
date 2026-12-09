# -*- coding: utf-8 -*-
import json, re

out = {}

# baseline r2cos
rows, last = [], None
for line in open("/root/exp/logs/r2cos.log", errors="ignore"):
    m = re.search(r"step\s+(\d+)/19080", line)
    if m:
        last = int(m.group(1))
    m = re.search(r"\[eval\] val ([0-9.]+)", line)
    if m and last is not None:
        rows.append([last * 524288, float(m.group(1))])
seen, clean = set(), []
for t, v in rows:
    if t in seen:
        continue
    seen.add(t)
    clean.append([t, v])
out["gpt2_baseline_124m"] = clean

def load_metrics(path):
    pts = []
    try:
        for line in open(path):
            r = json.loads(line)
            pts.append([r["tokens"], r["val_loss"]])
    except FileNotFoundError:
        pass
    return pts

out["s39_2ch_124m"] = load_metrics("/root/convmem/runs/convmem_124m_10b_a2/metrics.jsonl")
out["4ch_124m"] = load_metrics("/root/convmem/runs/convmem_4ch_124m_10b/metrics.jsonl")
out["A_s39_200m"] = load_metrics("/root/convmem/runs_cmp/cmp_s39_200m/metrics.jsonl")
out["B_s24_200m"] = load_metrics("/root/convmem/runs_cmp/cmp_s24_200m/metrics.jsonl")
json.dump(out, open("/root/convmem/curves_124m.json", "w"))
for k, v in out.items():
    print(k, len(v), v[-1] if v else None)
