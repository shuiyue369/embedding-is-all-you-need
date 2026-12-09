# -*- coding: utf-8 -*-
"""打印最终对照结果（含逐层行有效秩）。"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = os.path.join(ROOT, "results", "final_cmp.jsonl")
rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
order = {"std": 0, "matbase": 1, "mat3dlin": 2, "mat3d": 3}
rows.sort(key=lambda z: order.get(z["tag"], 9))

print(f"{'配置':>10}{'r':>3}{'参数量':>11}{'val_loss':>10}{'ppl':>9}"
      f"{'top1':>8}{'top5':>8}{'秒':>7}")
for z in rows:
    print(f"{z['tag']:>10}{z['r']:>3}{z['params']:>11,}{z['val_loss']:>10.4f}"
          f"{z['ppl']:>9.2f}{z['top1']*100:>7.2f}%{z['top5']*100:>7.2f}%"
          f"{z['secs']:>7.0f}")

print()
print("逐层行有效秩（上限 = r = 4；层 0..3 是三个 block + 末端归一化）：")
for z in rows:
    if z["r"] > 1:
        ranks = [L.get("row_eff_rank") for L in z["layers"]]
        coss = [L.get("row_abs_cos") for L in z["layers"]]
        print(f"  {z['tag']:>10}: 行有效秩 {ranks}")
        print(f"  {'':>10}  行间余弦 {coss}")

print()
base = [z for z in rows if z["tag"] == "std"][0]
print("相对 std 的差（val_loss 越低越好；top5 越高越好）：")
for z in rows:
    if z["tag"] == "std":
        continue
    print(f"  {z['tag']:>10}: val {z['val_loss']-base['val_loss']:+.4f}"
          f"   top1 {(z['top1']-base['top1'])*100:+.2f}pp"
          f"   top5 {(z['top5']-base['top5'])*100:+.2f}pp"
          f"   慢 {z['secs']/base['secs']:.1f}x")
