# -*- coding: utf-8 -*-
"""生成 exp_run.py 的 CONFIGS（只保留能精确匹配的预算点）。

自动剔除 |gap| > 5% 的预算点：16x64 矩阵模型有固定开销
pos(136x1024=139,264) + head(1024x2=2,050) ≈ 141K，
所以它的参数量下限约 0.29M —— 0.25M 预算点对它不可达。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exp_sweep import best_cfg, build, macs_std, macs_mat  # noqa
from exp_controlled import n_params  # noqa
from cls_understanding import TASKS, build_vocab  # noqa

BLOCKS = {2000: 4, 0: 3}
SCALES = (0.50, 1.00, 2.00)
GAP_MAX = 0.05

rows = []
for task in ("senti", "lcqmc"):
    for lim in (2000, 0):
        tr, va, te = TASKS[task][0]()
        if lim:
            tr = tr[:lim]
        vocab = build_vocab([t for x, _ in tr
                             for t in (x if isinstance(x, tuple) else [x])])
        V = len(vocab)
        nb = BLOCKS[lim]
        for sc in SCALES:
            for kind in ("std", "matrix"):
                cands = [(nb, ra, d) for ra in (2, 3, 4, 6, 8)
                         for d in ((64, 80, 96, 112, 128, 160, 192)
                                   if kind == "std" else (128,))]
                c = best_cfg(kind, V, 2, sc * 1e6, cands=cands)
                if abs(c["gap"]) > GAP_MAX:
                    rows.append((task, lim, sc, kind, None, c, V, nb))
                    continue
                real = n_params(build(kind, V, 2, c["r"], c["blocks"],
                                      c["ratio"], 0.0, 136, c["d"]))
                mac = (macs_std(c["d"], c["ratio"]) * nb + c["d"] if kind == "std"
                       else macs_mat(16, 64, c["ratio"]) * nb + 1024)
                rows.append((task, lim, sc, kind,
                             dict(r=c["r"], blocks=nb, ratio=c["ratio"], d=c["d"]),
                             (real, mac, c["gap"]), V, nb))

print("CONFIGS = {")
last = None
for task, lim, sc, kind, cfg, info, V, nb in rows:
    tag = f"{task} {'2k' if lim else 'all'}"
    if tag != last:
        print(f"    # ---- {tag} ----")
        last = tag
    if cfg is None:
        print(f"    # SKIP ({task}, {lim}, {sc:.2f}, \"{kind}\") "
              f"-> 预算不可达, 最优 gap={info['gap']*100:+.1f}%")
        continue
    real, mac, gap = info
    print(f'    ("{task}", {lim}, {sc:.2f}, "{kind}"): '
          f'dict(r={cfg["r"]}, blocks={nb}, ratio={cfg["ratio"]}, d={cfg["d"]}),'
          f'   # {real:,} 参 / {mac:,} MAC / gap {gap*100:+.2f}%')
print("}")
