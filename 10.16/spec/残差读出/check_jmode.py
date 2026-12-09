# -*- coding: utf-8 -*-
"""确认 /√r 这一项在训练模型里是否真的生效。

做法：同一个检查点、同一批输入，用 j_mode="sqrt" 与 "none" 各跑一次 forward，
直接比 attn 子模块的输出范数。若 ratio == √r，说明这一项确实在生效。
CPU 运行，不占 GPU。
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "train"))
from resread import Block, ResReadLM  # noqa: E402


def main():
    ck = torch.load(os.path.join(HERE, "ckpt", "r4_res_ext.pt"),
                    map_location="cpu", weights_only=False)
    sd = ck["model"]
    V = sd["tok.weight"].shape[0]
    torch.manual_seed(0)
    x = torch.randn(2, 32, 4, 512) * 0.5

    outs = {}
    for mode in ("sqrt", "none"):
        m = ResReadLM(V, d=512, r=4, n_blocks=2, readout="res", j_mode=mode)
        m.load_state_dict(sd)
        m.eval()
        blk = m.blocks[0]
        with torch.no_grad():
            o = blk.attn(x, causal=True)
        outs[mode] = o
        print("  j_mode={:<5} attn 输出范数 = {:.6f}".format(mode, float(o.norm())))

    a, b = outs["sqrt"], outs["none"]
    print()
    print("  比值 none/sqrt = {:.6f}".format(float(b.norm() / a.norm())))
    print("  √r (r=4)      = {:.6f}".format(4 ** 0.5))
    print("  逐元素是否严格成比例：",
          bool(torch.allclose(b, a * 2.0, atol=1e-5)))

    # 再看整模型 logits 是否不同
    with torch.no_grad():
        ids = torch.randint(0, V, (1, 16))
        r1 = []
        for mode in ("sqrt", "none"):
            m = ResReadLM(V, d=512, r=4, n_blocks=2, readout="res", j_mode=mode)
            m.load_state_dict(sd)
            m.eval()
            r1.append(m(ids))
        print("  整模型 logits 最大差异 = {:.3e}".format(
            float((r1[0] - r1[1]).abs().max())))


if __name__ == "__main__":
    main()
