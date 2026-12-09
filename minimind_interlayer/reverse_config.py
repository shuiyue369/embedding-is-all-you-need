# -*- coding: utf-8 -*-
"""反推 r4_aligned.pt 的完整配置，并验证能否复现 val 1.8905"""
import os
import sys
import itertools

import torch

MM = r"C:\Users\34318\Desktop\embedding is all you need\10.16\实验\minimind"
sys.path.insert(0, os.path.join(MM, "code"))
from smallmodel import SmallLM, get_data      # noqa: E402

CKPT = os.path.join(MM, "ckpt", "r4_aligned.pt")
ck = torch.load(CKPT, map_location="cpu", weights_only=False)
sd = ck["model"]

print("  === 检查点里的键与形状 ===")
for k in list(sd.keys())[:8]:
    print(f"    {k:<34} {tuple(sd[k].shape)}")
print(f"    ... 共 {len(sd)} 个键")
print(f"  epoch={ck.get('epoch')} opt_step={ck.get('opt_step')} best={ck.get('best')}")

# 从形状反推
V, d = sd["tok.weight"].shape
r = sd["row_emb"].shape[0]
wq = sd["blocks.0.Wq.weight"].shape            # (n_heads*hd, d)
wk = sd["blocks.0.Wk.weight"].shape            # (n_kv*hd, d)
gate_proj = sd["blocks.0.gate_proj.weight"].shape
nb = len({k.split(".")[1] for k in sd if k.startswith("blocks.")})
has_mlp_bias = any("bg" in k for k in sd)
has_gate = "gate" in sd
print(f"\n  推断: V={V} d={d} r={r} n_blocks={nb}")
print(f"        Wq {wq}  Wk {wk}  inter={gate_proj[0]}  mlp_bias={has_mlp_bias}  gate={has_gate}")

hd = 64
n_heads = wq[0] // hd
n_kv = wk[0] // hd
print(f"        n_heads={n_heads} n_kv={n_kv} hd={hd}")

m = SmallLM(vocab=V, d=d, r=r, n_blocks=nb, n_heads=n_heads, n_kv=n_kv, hd=hd,
            inter=gate_proj[0], readout="res" if has_gate else "mean",
            mlp_bias=has_mlp_bias)
miss, unexp = m.load_state_dict(sd, strict=False)
print(f"\n  加载: missing={list(miss)[:5]} ({len(miss)})  unexpected={list(unexp)[:5]} ({len(unexp)})")

# 找训练/验证数据
print("\n  === 试算 val ===")
for name in ("mm", "mm2", "mm_full"):
    try:
        tr, va = get_data(prefix=name, block=128, val="own")
        print(f"    get_data({name}) -> train {len(tr):,} val {len(va):,}")
        break
    except Exception as e:
        print(f"    get_data({name}) 失败: {type(e).__name__}")
