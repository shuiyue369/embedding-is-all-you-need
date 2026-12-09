# -*- coding: utf-8 -*-
"""内视注意力（Introspective Attention）

标准 GPT-2 small 主干；只把注意力打分改成

    I_{t,j} = q_t·k_j/√d_h + b_{t-j} + g_θ(F_{t,j})

F = [F1(16×64) | F2(16+1) | head_emb(8) | layer0_flag(1)]
    = 1024 + 17 + 8 + 1 = 1050

g_θ：每层一个、所有头共享的 1050→32→1 两层 MLP，最后一层零初始化。
起点因此严格等于标准点积注意力。
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

EPS = 1e-6
F2_DIM = 17


def gelu_new(x):
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x ** 3)))


class IntroScorer(nn.Module):
    """1050 → 32 → 1 的两层 MLP（每层一个，所有头共享）。"""

    def __init__(self, hd=64, n_head=12, hidden=32, emb=8):
        super().__init__()
        self.hd, self.n_head, self.hidden = hd, n_head, hidden
        self.w1_1 = nn.Linear(16 * hd, hidden)      # F1
        self.w1_2 = nn.Linear(F2_DIM, hidden)       # F2
        self.head_emb = nn.Parameter(torch.randn(n_head, emb) * 0.02)
        self.w1_emb = nn.Linear(emb, hidden)
        self.w1_flag = nn.Linear(1, hidden)
        self.w2 = nn.Linear(hidden, 1)
        nn.init.zeros_(self.w2.weight)              # 最后一层零初始化
        nn.init.zeros_(self.w2.bias)

    def head_bias(self, layer0):
        """head_emb 与 layer0 flag 折成 (n_head, hidden) 常数偏置（数学等价于拼接）。"""
        b = self.w1_emb(self.head_emb)
        if layer0:
            b = b + self.w1_flag.weight.view(1, -1)     # flag=1
        return b

    def block_weight(self, i):
        """第 i 个 F1 块的 (hd, hidden) 权重。"""
        return self.w1_1.weight[:, i * self.hd:(i + 1) * self.hd].t()

    def forward_chunk(self, q, kb, f2, hb):
        """q:(BH,Bq,hd) kb:(BH,Bk,hd) f2:(BH,Bq,Bk,17) hb:(BH,hidden) → (BH,Bq,Bk)"""
        Bq, Bk = q.shape[1], kb.shape[1]
        h = hb[:, None, None, :].expand(-1, Bq, Bk, -1)
        q4 = q.unsqueeze(2).expand(-1, -1, Bk, -1)      # (BH,Bq,Bk,hd)
        k4 = kb.unsqueeze(1).expand(-1, Bq, -1, -1)     # (BH,Bq,Bk,hd)
        qn = q / (q.norm(dim=-1, keepdim=True) + EPS)
        kn = kb / (kb.norm(dim=-1, keepdim=True) + EPS)
        qn4 = qn.unsqueeze(2).expand(-1, -1, Bk, -1)
        kn4 = kn.unsqueeze(1).expand(-1, Bq, -1, -1)
        blocks = (
            q4, k4, q4 + k4, q4 - k4, (q4 - k4).abs(), (q4 - k4) ** 2,
            q4 * k4, q4 ** 2, k4 ** 2,
            torch.maximum(q4, k4), torch.minimum(q4, k4),
            qn4, kn4, qn4 * kn4, (qn4 - kn4).abs(), (qn4 - kn4) ** 2,
        )
        for i, blk in enumerate(blocks):
            h = h + blk @ self.block_weight(i)
        h = h + f2 @ self.w1_2.weight.t() + self.w1_2.bias
        h = F.gelu(h)
        return self.w2(h).squeeze(-1)


class IntroAttention(nn.Module):
    def __init__(self, d=768, n_head=12, ctx=1024, chunk=128, scorer_on=True):
        super().__init__()
        self.d, self.n_head, self.hd, self.ctx = d, n_head, d // n_head, ctx
        self.chunk, self.scorer_on = chunk, scorer_on
        self.ckpt = False
        self.c_attn = nn.Linear(d, 3 * d)
        self.c_proj = nn.Linear(d, d)
        self.rel_bias = nn.Parameter(torch.zeros(n_head, ctx))
        self.scorer = IntroScorer(hd=self.hd, n_head=n_head)

    def forward(self, x, mask, prev, r_cur, r_prev, layer0):
        B, T, _ = x.shape
        H, hd = self.n_head, self.hd
        qkv = self.c_attn(x).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]                 # (B,H,T,hd)

        dot = (q @ k.transpose(-2, -1)) * (hd ** -0.5)   # (B,H,T,T)

        idx = torch.arange(T, device=x.device)
        dist = (idx[:, None] - idx[None, :]).clamp_min(0)
        S = dot + self.rel_bias[:, dist][None]

        if self.scorer_on:
            S = S + self._intro_term(q, k, v, prev, r_cur, r_prev, layer0, dist)

        S = S.float().masked_fill(mask, float("-inf"))
        A = F.softmax(S, dim=-1).to(x.dtype)
        O = (A @ v).transpose(1, 2).reshape(B, T, self.d)
        return self.c_proj(O), A

    # ------------------------------------------------------------ 内视项
    def _intro_term(self, q, k, v, prev, r_cur, r_prev, layer0, dist):
        B, H, T, hd = q.shape
        BH = B * H
        C = self.chunk
        qf = q.reshape(BH, T, hd)
        vf = v.reshape(BH, T, hd)
        kf = k.reshape(BH, T, hd)

        hb = self.scorer.head_bias(layer0).repeat(B, 1)   # (BH,hidden)
        add = torch.empty(B, H, T, T, device=q.device, dtype=q.dtype)

        # 逐 token 的量（供 F2 广播）
        if prev is None:
            nrt = nct = nrj = ncj = None
        else:
            nrt = (r_cur.norm(dim=-1) / (r_cur.norm(dim=-1) + EPS))
            dr = r_cur - r_prev
            nrt = dr.norm(dim=-1) / (r_cur.norm(dim=-1) + EPS)          # (B,T)
            nct = F.cosine_similarity(dr, r_cur, dim=-1, eps=EPS)        # (B,T)
            nrj, ncj = nrt, nct

        for t0 in range(0, T, C):
            t1 = min(T, t0 + C)
            for j0 in range(0, t1, C):
                j1 = min(T, j0 + C)
                f2 = self._f2(prev, q, v, t0, t1, j0, j1, layer0,
                              nrt, nct, nrj, ncj, dist)       # (BH,Bq,Bk,17)
                # 分块 + gradient checkpointing：反向重算，避免 16 个特征块常驻图
                if self.ckpt:
                    out = checkpoint(self.scorer.forward_chunk, qf[:, t0:t1],
                                     kf[:, j0:j1], f2, hb, use_reentrant=False)
                else:
                    out = self.scorer.forward_chunk(qf[:, t0:t1], kf[:, j0:j1], f2, hb)
                add[:, :, t0:t1, j0:j1] = out.view(B, H, t1 - t0, j1 - j0)
        return add

    def _f2(self, prev, q, v, t0, t1, j0, j1, layer0, nrt, nct, nrj, ncj, dist):
        B, H, T, _ = q.shape
        Bq, Bk = t1 - t0, j1 - j0
        dev = q.device
        feats = []

        if prev is None:                        # 第 0 层：全部置零
            for _ in range(11):
                feats.append(torch.zeros(B, H, Bq, Bk, device=dev, dtype=q.dtype))
        else:
            A = prev["A"][:, :, t0:t1, j0:j1].to(q.dtype)          # (B,H,Bq,Bk) stop-grad
            feats.append(A)                                         # 1
            feats.append(A.mean(1, keepdim=True).expand(-1, H, -1, -1))   # 2
            feats.append(A.var(1, keepdim=True).expand(-1, H, -1, -1))    # 3
            et = prev["ent_t"][:, :, t0:t1, None].expand(-1, -1, -1, Bk)  # 4
            ej = prev["ent_t"][:, :, None, j0:j1].expand(-1, -1, Bq, -1)  # 5（因果版：取 j 行自身）
            mt = prev["max_t"][:, :, t0:t1, None].expand(-1, -1, -1, Bk)  # 6
            mj = prev["max_t"][:, :, None, j0:j1].expand(-1, -1, Bq, -1)  # 7（因果版：取 j 行自身）
            feats += [et, ej, mt, mj]
            feats.append(nrt[:, None, t0:t1, None].expand(-1, H, -1, Bk))  # 8
            feats.append(nrj[:, None, None, j0:j1].expand(-1, H, Bq, -1))  # 9
            feats.append(nct[:, None, t0:t1, None].expand(-1, H, -1, Bk))  # 10
            feats.append(ncj[:, None, None, j0:j1].expand(-1, H, Bq, -1))  # 11

        qc = q[:, :, t0:t1]                       # (B,H,Bq,hd)
        vc = v[:, :, j0:j1]                       # (B,H,Bk,hd)
        feats.append(torch.einsum("bhqd,bhkd->bhqk", qc, vc))                  # 12
        feats.append(F.cosine_similarity(qc[..., None, :], vc[:, :, None], dim=-1, eps=EPS))  # 13
        feats.append(vc.norm(dim=-1)[:, :, None, :].expand(-1, -1, Bq, -1))    # 14
        d = dist[t0:t1, j0:j1].to(q.dtype)
        feats.append((d / 1024.0).expand(B, H, -1, -1))                        # 15
        feats.append((torch.log1p(d) / math.log(1025.0)).expand(B, H, -1, -1))  # 16
        # 17：layer0 标记由 scorer.head_bias 里的 w1_flag 承担，这里补一个常量 0 占位
        feats.append(torch.zeros(B, H, Bq, Bk, device=dev, dtype=q.dtype))

        F_ = torch.stack(feats, dim=-1).reshape(B * H, Bq, Bk, F2_DIM)
        return F_.detach()                        # 全部 stop-gradient


class Block(nn.Module):
    def __init__(self, d=768, n_head=12, ctx=1024, chunk=128, scorer_on=True):
        super().__init__()
        self.ln_1 = nn.LayerNorm(d, eps=1e-5)
        self.attn = IntroAttention(d, n_head, ctx, chunk, scorer_on)
        self.ln_2 = nn.LayerNorm(d, eps=1e-5)
        self.c_fc = nn.Linear(d, 4 * d)
        self.c_pr = nn.Linear(4 * d, d)


class GPT2Intro(nn.Module):
    def __init__(self, vocab=50257, n_pos=1024, d=768, n_layer=12, n_head=12,
                 chunk=128, scorer_on=True):
        super().__init__()
        self.vocab, self.n_pos, self.d, self.n_layer, self.n_head = vocab, n_pos, d, n_layer, n_head
        self.wte = nn.Embedding(vocab, d)
        self.wpe = nn.Embedding(n_pos, d)
        self.blocks = nn.ModuleList([Block(d, n_head, n_pos, chunk, scorer_on)
                                     for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d, eps=1e-5)
        self.apply(self._init)
        # apply 会把 scorer.w2 也覆盖成 N(0,0.02)，这里必须重新清零，
        # 否则零初始化等价性不成立（起点与标准点积注意力不同）
        for blk in self.blocks:
            nn.init.zeros_(blk.attn.scorer.w2.weight)
            nn.init.zeros_(blk.attn.scorer.w2.bias)
        for name, p in self.named_parameters():
            if name.endswith("c_pr.weight") or name.endswith("c_proj.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, idx, mask=None):
        B, T = idx.shape
        dev = idx.device
        if mask is None:
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), diagonal=1)
        x = self.wte(idx) + self.wpe(torch.arange(T, device=dev))[None]
        prev = None
        r_prev = None
        for l, blk in enumerate(self.blocks):
            r_cur = x
            u = blk.ln_1(x)
            out, A = blk.attn(u, mask, prev, r_cur, r_prev, l == 0)
            x = x + out
            x = x + blk.c_pr(gelu_new(blk.c_fc(blk.ln_2(x))))
            prev = self._stats(A.detach())
            r_prev = r_cur
        x = self.ln_f(x)
        return x @ self.wte.weight.t()

    @staticmethod
    @torch.no_grad()
    def _stats(A):
        """把上一层注意力压缩成 F2 需要的统计量（全部 stop-grad）。"""
        Af = A.float()
        ent_t = -(Af.clamp_min(1e-9).log() * Af).sum(-1)          # (B,H,T)
        ent_j = -(Af.clamp_min(1e-9).log() * Af).sum(-2)          # (B,H,T)
        return {"A": Af, "ent_t": ent_t, "ent_j": ent_j,
                "max_t": Af.max(-1).values, "max_j": Af.max(-2).values}

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
