# -*- coding: utf-8 -*-
"""比较各 run 的共享权重从初始化走了多远 —— 检验"矩阵机制是否拖慢了骨干的优化"。

初始化是确定的：build(r=1, seed=1337) 的共享权重与 r>1 完全一致（已验证 0.000e+00）。
所以 ||W_trained − W_init|| 可以作为"骨干学了多少"的度量。

用法: python3 _update_norm.py
"""
import sys

import torch

sys.path.insert(0, "/root/exp/code")
from gpt2_matrix import build                     # noqa: E402


def load_sd(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ck["model"], ck.get("opt_step", ck.get("step")), ck.get("r")


def main():
    torch.manual_seed(1337)
    init = build(r=1).state_dict()

    runs = [("r=1", "/root/exp/ckpt/r1_full.pt"),
            ("r=3", "/root/exp/ckpt/r3_full.pt"),
            ("r=4", "/root/exp/ckpt/r4_full.pt"),
            ("r=4core", "/root/exp/ckpt/r4core_full.pt"),
            ("r4x5", "/root/exp/ckpt/r4x5_full.pt")]
    import os
    base_n = None
    print("  模型      step   共享权重位移 ||ΔW||   相对 r=1   最大单张量位移")
    for name, path in runs:
        if not os.path.exists(path):
            continue
        sd, step, r = load_sd(path)
        tot = 0.0
        mx = 0.0
        n = 0
        for k, v in sd.items():
            if k not in init or init[k].shape != v.shape:
                continue
            d = (v.float() - init[k].float())
            tot += float(d.pow(2).sum())
            mx = max(mx, float(d.abs().max()))
            n += 1
        tot = tot ** 0.5
        if name == "r=1":
            base_n = tot
        rel = f"{tot/base_n*100:5.1f}%" if base_n else "  —  "
        print(f"  {name:8s}  {step:>4}   {tot:18.3f}    {rel}    {mx:.5f}   ({n} 张量)")


if __name__ == "__main__":
    main()
