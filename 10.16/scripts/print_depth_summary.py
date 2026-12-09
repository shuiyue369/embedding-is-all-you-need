# -*- coding: utf-8 -*-
"""打印深度实验汇总表。"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = [json.loads(l) for l in open(os.path.join(ROOT, "results", "depth_blocks.jsonl"),
                                encoding="utf-8") if l.strip()]
seen = {}
for z in d:
    seen[(z["blocks"], z["r"])] = z
print("blocks  r   params       tok:par  val_loss  ppl     top1    top5    rowrank/上限  cos")
for k in sorted(seen):
    z = seen[k]
    print(f"{k[0]:>6} {k[1]:>2}  {z['params']:>10,}  {z['token_param_ratio']:>5.1f}  "
          f"{z['val_loss']:>8.4f}  {z['val_ppl']:>6.2f}  {z['val_acc']*100:>6.2f}%  "
          f"{z['val_acc_top5']*100:>6.2f}%  "
          f"{str(z.get('row_eff_rank')):>6}/{k[1]:<3}  {z.get('row_abs_cos')}")
