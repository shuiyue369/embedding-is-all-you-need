# -*- coding: utf-8 -*-
"""逐组件参数差额：d 从 256 减到 128 时，省下的参数分别去了哪里。

对每个组件算 Δ = 参数量(d=256) - 参数量(d=128)，
正数表示该组件"释放"了多少预算出来。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from exp_shape_optimum import build_shape  # noqa

V, MAXLEN, NB, MLP = 6000, 256, 3, 2.0


def comp(model):
    def n(mod):
        return sum(p.numel() for p in mod.parameters())
    b = model.blocks[0]
    return {
        "q  (X·W_q)": n(b.q), "k  (X·W_k)": n(b.k), "v  (X·W_v)": n(b.v),
        "o  (输出投影)": n(b.o), "fc1 (MLP 上投影)": n(b.fc1),
        "fc2 (MLP 下投影)": n(b.fc2), "block 内 norm": n(b.ln1) + n(b.ln2),
        "tok 嵌入(+绑定头)": model.tok.weight.numel(), "emb_v": n(model.emb_v),
        "位置嵌入": model.pos.weight.numel(), "ln_f": n(model.ln_f),
    }


def total(model):
    return sum(p.numel() for p in model.parameters())


# 等参数实验的两端：r/d=0.016 (4x256, emb 164) -> r/d=0.062 (8x128, emb 333)
A = build_shape(V, 4, 256, NB, 164, MLP)      # d=256
B = build_shape(V, 8, 128, NB, 333, MLP)      # d=128
ca, cb = comp(A), comp(B)

print("=" * 88)
print("单个 block 内部 —— d=256 vs d=128（×3 个 block）")
print("=" * 88)
print(f"{'组件':<22}{'d=256':>13}{'d=128':>13}{'差额':>13}{'公式':>16}")
per = {"q  (X·W_q)": "d²", "k  (X·W_k)": "d²", "v  (X·W_v)": "d²",
       "o  (输出投影)": "d²", "fc1 (MLP 上投影)": "d·hid", "fc2 (MLP 下投影)": "hid·d",
       "block 内 norm": "2d"}
tot_delta = 0
for k in ("q  (X·W_q)", "k  (X·W_k)", "v  (X·W_v)", "o  (输出投影)",
          "fc1 (MLP 上投影)", "fc2 (MLP 下投影)", "block 内 norm"):
    dl = ca[k] - cb[k]
    tot_delta += dl
    print(f"{k:<22}{ca[k]:>13,}{cb[k]:>13,}{dl:>13,}{per[k]:>16}")
print(f"{'单 block 合计':<22}{sum(ca[k] for k in per):>13,}"
      f"{sum(cb[k] for k in per):>13,}{tot_delta:>13,}")
print(f"{'×3 个 block':<22}{3*sum(ca[k] for k in per):>13,}"
      f"{3*sum(cb[k] for k in per):>13,}{3*tot_delta:>13,}")

print()
print("=" * 88)
print("全模型：省下的预算流向了哪里")
print("=" * 88)
print(f"{'组件':<22}{'d=256':>13}{'d=128':>13}{'差额':>13}{'占释放额':>11}")
released = 3 * tot_delta
rows = [("tok 嵌入(+绑定头)", ca["tok 嵌入(+绑定头)"], cb["tok 嵌入(+绑定头)"]),
        ("emb_v", ca["emb_v"], cb["emb_v"]),
        ("位置嵌入", ca["位置嵌入"], cb["位置嵌入"]),
        ("q  (X·W_q) ×3", 3 * ca["q  (X·W_q)"], 3 * cb["q  (X·W_q)"]),
        ("k  (X·W_k) ×3", 3 * ca["k  (X·W_k)"], 3 * cb["k  (X·W_k)"]),
        ("v  (X·W_v) ×3", 3 * ca["v  (X·W_v)"], 3 * cb["v  (X·W_v)"]),
        ("o  (输出投影) ×3", 3 * ca["o  (输出投影)"], 3 * cb["o  (输出投影)"]),
        ("fc1 (MLP 上) ×3", 3 * ca["fc1 (MLP 上投影)"], 3 * cb["fc1 (MLP 上投影)"]),
        ("fc2 (MLP 下) ×3", 3 * ca["fc2 (MLP 下投影)"], 3 * cb["fc2 (MLP 下投影)"]),
        ("block 内 norm ×3", 3 * ca["block 内 norm"], 3 * cb["block 内 norm"]),
        ("ln_f", ca["ln_f"], cb["ln_f"])]
for name, a, b in rows:
    dl = a - b
    print(f"{name:<22}{a:>13,}{b:>13,}{dl:>13,}{100*dl/released:>10.1f}%")
print(f"{'总计':<22}{total(A):>13,}{total(B):>13,}{total(A)-total(B):>13,}")

print()
print("=" * 88)
print("结论")
print("=" * 88)
qkv = sum(3 * (ca[k] - cb[k]) for k in ("q  (X·W_q)", "k  (X·W_k)", "v  (X·W_v)"))
qkvo = qkv + 3 * (ca["o  (输出投影)"] - cb["o  (输出投影)"])
mlp = sum(3 * (ca[k] - cb[k]) for k in ("fc1 (MLP 上投影)", "fc2 (MLP 下投影)"))
emb = (ca["tok 嵌入(+绑定头)"] - cb["tok 嵌入(+绑定头)"]) + \
      (ca["emb_v"] - cb["emb_v"])
print(f"  block 释放总额            {released:>12,}")
print(f"    ├ QKV 三项合计          {qkv:>12,}  ({100*qkv/released:.1f}% of 释放额)")
print(f"    ├ 输出投影 o            {3*(ca['o  (输出投影)']-cb['o  (输出投影)']):>12,}"
      f"  ({100*3*(ca['o  (输出投影)']-cb['o  (输出投影)'])/released:.1f}%)")
print(f"    ├ QKVO 小计             {qkvo:>12,}  ({100*qkvo/released:.1f}%)")
print(f"    ├ MLP (fc1+fc2)         {mlp:>12,}  ({100*mlp/released:.1f}%)")
print(f"    └ norm(+ln_f)           {released-qkvo-mlp:>12,}"
      f"  ({100*(released-qkvo-mlp)/released:.1f}%)")
print(f"  token 侧接收              {emb:>12,}  ({100*emb/released:.1f}% of 释放额)")
print(f"    ├ tok 嵌入(+绑定头)     {ca['tok 嵌入(+绑定头)']-cb['tok 嵌入(+绑定头)']:>12,}"
      f"   <- emb_rank 164 -> 333")
print(f"    └ emb_v                 {ca['emb_v']-cb['emb_v']:>12,}   <- emb_rank x r*d")
print(f"  位置嵌入(不变)            {ca['位置嵌入']-cb['位置嵌入']:>12,}")
