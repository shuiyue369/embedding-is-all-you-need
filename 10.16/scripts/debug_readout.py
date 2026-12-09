# -*- coding: utf-8 -*-
"""排查：读出的 row_bias 在完整训练路径里到底有没有起作用。"""
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import corpora  # noqa
from rowmodel_pg import RowTransformerPG  # noqa

DEV = "cuda"


def build(vocab, r, ro, ri, seed=0):
    torch.manual_seed(seed)
    return RowTransformerPG(vocab, d=256, r=r, n_blocks=2, n_heads=4,
                            causal=True, readout=ro, readout_row_init=ri).to(DEV)


def probe(tag, m, x, y):
    m.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = m(x)
        loss = F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1))
    m.zero_grad(set_to_none=True)
    loss.backward()
    rb = getattr(m, "row_bias", None)
    print(f"{tag:>18}: loss={loss.item():.6f} "
          f"row_bias.grad={'None' if rb is None or rb.grad is None else [round(v,6) for v in rb.grad.tolist()[:4]]} "
          f"row_q.grad={'None' if not hasattr(m,'row_q') or m.row_q.grad is None else round(m.row_q.grad.norm().item(),6)}")
    return loss.item()


def main():
    pl = corpora.load_poems(600)
    stoi, itos = corpora.build_char_vocab(pl[:-300], max_vocab=400)
    tr = corpora.encode_stream(pl[:-300], stoi)
    torch.manual_seed(123)
    x = torch.randint(0, len(itos), (8, 64), device=DEV)
    y = torch.randint(0, len(itos), (8, 64), device=DEV)

    ms = {}
    for tag, ro, ri in (("sum", "sum", 0.0), ("attn0", "attn", 0.0),
                        ("attn2", "attn", 2.0)):
        ms[tag] = build(len(itos), 8, ro, ri)
        probe(tag, ms[tag], x, y)

    print("\n检查两件事：")
    print("1) 同一个输出，把 row_bias 换成别的值，输出会不会变")
    m = ms["attn2"]
    with torch.no_grad():
        o1 = m(x).float()
        keep = m.row_bias.detach().clone()
        m.row_bias.copy_(torch.zeros_like(m.row_bias))
        o2 = m(x).float()
        m.row_bias.copy_(keep)
    print(f"   原来 (init=2) 与其他值的最大差 = {(o1-o2).abs().max().item():.6f}")
    print("2) 直接对 row_bias 做梯度检查（上一格 row_bias.grad 是 None 就说明它没进计算图）")
    m.zero_grad(set_to_none=True)
    st = m.forward_rows(x)
    w = m._row_weights(st[-1])
    w.sum().backward()
    print(f"   row_bias.grad = {None if m.row_bias.grad is None else [round(v,6) for v in m.row_bias.grad.tolist()[:4]]}")


if __name__ == "__main__":
    main()
