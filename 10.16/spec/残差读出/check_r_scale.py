# -*- coding: utf-8 -*-
"""嵌套初始化下测 attn 输出范数随 r 的增长阶。

为什么要嵌套：不同 r 单独初始化时，随机数流不同、共享矩阵取值不同，
跨 r 比较 ‖out‖ 会把「初始化噪声」混进「r 的影响」。
这里先建 r=4 的模型，再把它的前 r 行（row_emb / bq / bk / bv / n1.g / n2.g /
B 的前 r×r 块）和全部共享矩阵拷到 r=1、r=2 上，做到严格嵌套。
"""
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "train"))
from resread import ResReadLM  # noqa: E402

PER_ROW = ("row_emb", "bq", "bk", "bv", "n1.g", "n2.g")


def nested_state(sd, r):
    keep = {}
    for k, v in sd.items():
        if k == "gate":
            keep[k] = v[:r - 1].clone() if r > 1 else None
        elif k == "row_emb" or k.endswith(PER_ROW):
            keep[k] = v[:r].clone()
        elif k.endswith(".B"):
            keep[k] = v[:r, :r].clone()
        elif k == "nf.g":
            keep[k] = v.clone()
        else:
            keep[k] = v.clone()
    return {k: v for k, v in keep.items() if v is not None}


def attn_norm(sd, r, mode, ids):
    torch.manual_seed(0)
    m = ResReadLM(4002, d=512, r=r, n_blocks=2, readout="res", j_mode=mode)
    m.load_state_dict(nested_state(sd, r), strict=True)
    m.eval()
    with torch.no_grad():
        x = m.tok(ids)[:, :, None, :] + m.row_emb[None, None]
        o = m.blocks[0].attn(x, causal=True)
    return float(o.norm())


def main():
    torch.manual_seed(0)
    ref = ResReadLM(4002, d=512, r=4, n_blocks=2, readout="res", j_mode="none")
    sd = ref.state_dict()
    torch.manual_seed(0)
    ids = torch.randint(0, 4002, (2, 32))

    print("=== 嵌套初始化（共享矩阵取值完全相同）===")
    print("{:>3} {:>10} {:>10} {:>10}".format("r", "none", "÷√r", "÷r"))
    none, sq, div = {}, {}, {}
    for r in (1, 2, 4):
        n = attn_norm(sd, r, "none", ids)
        none[r], sq[r], div[r] = n, n / math.sqrt(r), n / r
        print("{:>3} {:>10.2f} {:>10.2f} {:>10.2f}".format(
            r, none[r], sq[r], div[r]))

    print()
    print("  相对 r=1 的倍数（理想不变=1.000）")
    for name, d in (("none", none), ("÷√r", sq), ("÷r", div)):
        print("    {:<6} r=2: {:.3f}   r=4: {:.3f}".format(
            name, d[2] / d[1], d[4] / d[1]))

    # 行间相似度（决定该除什么）
    print()
    print("=== 行间余弦相似度（决定正确系数）===")
    with torch.no_grad():
        x = ref.tok(ids)[:, :, None, :] + ref.row_emb[None, None]
        h = ref.blocks[0].n1(x)
        hn = torch.nn.functional.normalize(h, dim=-1)
        c = torch.einsum("blid,bljd->blij", hn, hn)
        r = h.shape[2]
        off = c[:, :, ~torch.eye(r, dtype=torch.bool)]
        print("  嵌入后 x      行间 cos = {:.4f}".format(
            float(torch.nn.functional.normalize(x, -1).
                  mul(torch.nn.functional.normalize(x, -1).roll(1, 2)).sum(-1).mean())))
        print("  block0 n1 后  行间 cos = {:.4f}".format(float(off.mean())))
        v = ref.blocks[0].Wv(h) + ref.blocks[0].bv
        vn = torch.nn.functional.normalize(v, dim=-1)
        cv = torch.einsum("blid,bljd->blij", vn, vn)
        offv = cv[:, :, ~torch.eye(r, dtype=torch.bool)]
        print("  v 本身        行间 cos = {:.4f}".format(float(offv.mean())))

    # 训练后的检查点
    ck = torch.load(os.path.join(HERE, "ckpt", "r4_res_ext.pt"),
                    map_location="cpu", weights_only=False)
    m2 = ResReadLM(4002, d=512, r=4, n_blocks=2, readout="res", j_mode="none")
    m2.load_state_dict(ck["model"])
    m2.eval()
    print()
    print("=== 训练后（r4_res_ext）===")
    with torch.no_grad():
        x2 = m2.tok(ids)[:, :, None, :] + m2.row_emb[None, None]
        h2 = m2.blocks[0].n1(x2)
        hn2 = torch.nn.functional.normalize(h2, dim=-1)
        c2 = torch.einsum("blid,bljd->blij", hn2, hn2)
        off2 = c2[:, :, ~torch.eye(4, dtype=torch.bool)]
        print("  block0 n1 后  行间 cos = {:.4f}".format(float(off2.mean())))
        v2 = m2.blocks[0].Wv(h2) + m2.blocks[0].bv
        vn2 = torch.nn.functional.normalize(v2, dim=-1)
        cv2 = torch.einsum("blid,bljd->blij", vn2, vn2)
        offv2 = cv2[:, :, ~torch.eye(4, dtype=torch.bool)]
        print("  v 本身        行间 cos = {:.4f}".format(float(offv2.mean())))
        print("  attn 输出范数（none）  = {:.2f}".format(
            float(m2.blocks[0].attn(x2, causal=True).norm())))


if __name__ == "__main__":
    main()
