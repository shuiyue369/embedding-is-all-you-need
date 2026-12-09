# -*- coding: utf-8 -*-
"""把今天所有实验数据原样导出为纯文本，供人工逐条核对（不做任何解释）。"""
import glob
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results")

FILES = [
    "r_only_d64.json", "r_only_d64_rowsplit.json", "r_only_d64_temp.json",
    "r_only_d64_rowattn.json", "rowattn_final.json", "rowattn_h4.json",
    "rowattn2.json", "d256_h4.json", "d256_r8.json",
    "shape_ratio.json", "shape_ratio_eqparam.json", "norm_slot.json",
    "norm_row.json", "attn_calib.json", "layerwise_var.json",
    "sweep2k_senti.json", "sweepfull_senti.json",
    "sweep2k_lcqmc.json", "sweepfull_lcqmc.json",
]
for f in FILES:
    p = os.path.join(RES, f)
    if not os.path.exists(p):
        continue
    print("=" * 100)
    print(f"文件: results/{f}")
    print("=" * 100)
    try:
        d = json.load(open(p, encoding="utf-8"))
    except Exception as e:
        print(f"  读取失败 {e}")
        continue
    if isinstance(d, list):
        for i, z in enumerate(d):
            if not isinstance(z, dict):
                continue
            print(f"--- 第 {i+1} 条 ---")
            for k, v in z.items():
                if k in ("hist", "grad_norm_by_layer", "tau_per_block",
                         "eff_rows", "scaled_score_std", "sv_mean"):
                    print(f"  {k} = {v}")
                else:
                    print(f"  {k} = {v}")
    else:
        print(json.dumps(d, ensure_ascii=False, indent=1)[:4000])
    print()
