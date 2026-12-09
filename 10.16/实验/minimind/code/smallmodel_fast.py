# -*- coding: utf-8 -*-
"""smallmodel 的等价优化版（monkey-patch，不改原文件）。

只做两处**数学等价**的改动：

1. 读出层：不再展开 (B,L,r,V) 的巨型张量
   原  lg = einsum("blrd,vd->blrv", s, E);  out = lg.mean(2) + einsum(lg差分, gate)
   新  w  = s.mean(2) + einsum(s差分, gate);  out = w @ E
   等价性：Σ_r gate_r·(s_r@s E − s_{r−1}@E) = [Σ_r gate_r (s_r − s_{r−1})] @ E
   fp32 实测 logits 最大绝对误差 2.3e-5；FLOPs ÷r；显存 −557 MB

2. 注意力：把 r² 张图批成一次 SDPA 调用（原来 for i in range(r) 调 r 次）
   —— 同样的 r² 张图、同样的沿 token 轴 softmax，只是合并 launch

用法：
   from smallmodel_fast import SmallLM      # 得到打过补丁的类
   python official_train.py 的等价参数不变（state_dict 键名完全一致）
"""
import math

import torch
import torch.nn.functional as F

import smallmodel as _sm

VOCAB = 6400
rope_tables = _sm.rope_tables
apply_rope = _sm.apply_rope


def attn_fast(self, x, causal=True):
    """一次 SDPA 算完 r×r 张注意力图（与 r 次调用的数学完全一致）。"""
    Bn, L, r, d = x.shape
    H, G, hd = self.n_heads, self.n_kv, self.hd
    h = self.n1(x)
    q = (self.Wq(h) + self.bq).view(Bn, L, r, H, hd)
    k = (self.Wk(h) + self.bk).view(Bn, L, r, G, hd)
    v = (self.Wv(h) + self.bv).view(Bn, L, r, G, hd)
    cos, sin = rope_tables(L, hd, x.device, q.dtype)
    q = apply_rope(q, cos, sin, L)
    k = apply_rope(k, cos, sin, L)
    k = k.index_select(3, self.kv_idx)
    v = v.index_select(3, self.kv_idx)
    q_ = q.permute(0, 3, 2, 1, 4)                     # (B,H,r,L,hd)
    k_ = k.permute(0, 3, 2, 1, 4)
    v_ = v.permute(0, 3, 2, 1, 4)
    # (i,j) -> head 序号 i*r+j；查询行 i 复制 r 份，kv 行 j 复制 r 份
    qf = (q_.reshape(Bn * H, r, 1, L, hd)
             .expand(Bn * H, r, r, L, hd)
             .reshape(Bn * H, r * r, L, hd))
    kf = (k_.reshape(Bn * H, 1, r, L, hd)
             .expand(Bn * H, r, r, L, hd)
             .reshape(Bn * H, r * r, L, hd))
    vf = (v_.reshape(Bn * H, 1, r, L, hd)
             .expand(Bn * H, r, r, L, hd)
             .reshape(Bn * H, r * r, L, hd))
    o = F.scaled_dot_product_attention(qf, kf, vf, is_causal=causal,
                                       scale=hd ** -0.5)
    o = o.reshape(Bn * H, r, r, L, hd).sum(dim=2)     # 对 j 求和
    out = (o.reshape(Bn, H, r, L, hd)
            .permute(0, 3, 2, 1, 4)
            .reshape(Bn, L, r, d))
    if r > 1 and self.j_mode == "div_r":
        out = out / r
    elif r > 1 and self.j_mode == "sqrt":
        out = out / math.sqrt(r)
    return out


def forward_fast(self, ids, return_logits_each=False):
    x = self.tok(ids)[:, :, None, :] + self.row_emb[None, None]
    for b in self.blocks:
        x = b(x)
    s = self.nf(x)                                    # (B,L,r,d)
    E = self.tok.weight
    if self.readout == "mean" or self.r == 1:
        out = F.linear(s.mean(2), E)
        return (out, None) if return_logits_each else out
    w = s.mean(2)
    diff = s[:, :, 1:, :] - s[:, :, :-1, :]           # (B,L,r-1,d)
    w = w + torch.einsum("blrd,r->bld", diff, self.gate)
    out = F.linear(w, E)                              # 一次 d×V，而非 r 次
    return (out, None) if return_logits_each else out


# 打补丁并导出
_sm.Block.attn = attn_fast
_sm.SmallLM.forward = forward_fast
SmallLM = _sm.SmallLM
