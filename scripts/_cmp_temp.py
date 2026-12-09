# -*- coding: utf-8 -*-
"""对比：带可学习温度 vs 不带（行独立偏置）"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")
NEW = os.path.join(RES, "r_only_d64_temp.json")
OLD = os.path.join(RES, "r_only_d64_rowsplit.json")
PRE = os.path.join(RES, "r_only_d64.json")


def load(p):
    if not os.path.exists(p):
        return {}
    return {z["r"]: z for z in json.load(open(p, encoding="utf-8"))}


new, old, pre = load(NEW), load(OLD), load(PRE)
if not new:
    print("temp 版还没落盘")
    raise SystemExit
print("temp 版已完成 r =", sorted(new))
print("=" * 104)
print("【带可学习温度 learn_temp=True】")
print(f"{'r':>4}{'train':>9}{'val':>9}{'val_acc':>9}{'ppl':>9}"
      f"{'tau均值':>9}{'有效行':>8}{'放缩后std':>11}{'秒':>7}")
for r in sorted(new):
    z = new[r]
    tau = f"{z['tau_mean']:.4f}" if z.get("tau_mean") is not None else "-"
    print(f"{r:>4}{z['train_loss']:>9.4f}{z['val_loss']:>9.4f}"
          f"{z['val_acc']*100:>8.2f}%{z['val_ppl']:>9.2f}{tau:>9}"
          f"{z['eff_rows'][0]:>8.2f}{z['scaled_score_std'][0]:>11.3f}"
          f"{z['secs']:>7.0f}")

print()
print("【三版对照】唯一区别：注意力放缩的处理方式")
print(f"{'r':>4} | {'旧:r行相同':>22} | {'行独立偏置':>22} | {'+可学习温度':>22}")
print(f"{'':>4} | {'val_acc':>10}{'ppl':>11} | {'val_acc':>10}{'ppl':>11} | "
      f"{'val_acc':>10}{'ppl':>11}")
for r in sorted(new):
    a, b, c = pre.get(r), old.get(r), new.get(r)
    fa = f"{a['val_acc']*100:9.2f}%{a['val_ppl']:11.2f}" if a else " " * 21
    fb = f"{b['val_acc']*100:9.2f}%{b['val_ppl']:11.2f}" if b else " " * 21
    fc = f"{c['val_acc']*100:9.2f}%{c['val_ppl']:11.2f}" if c else " " * 21
    print(f"{r:>4} | {fa} | {fb} | {fc}")
