# -*- coding: utf-8 -*-
"""近似内视打分器：固定随机投影 64 → 8 维，在低维空间构造关系特征。

    q̂ = P q,  k̂ = P k          （P 固定，不学习，逐层逐头一份）
    F̃ = [q̂ (8) | k̂ (8) | q̂⊙k̂ (64)]                → 80 维
    δ = MLP(F̃_scalars)                                → 80 + 22 → 16 → 1

每对成本约 90×16 = 1,440 次乘加（原 33,600 的 1/23）。

边界（必须写进报告）：
  · 内积/范数/距离有随机投影的期望近似依据；
  · 逐通道绝对差、max、min **不再**与原始 64 维等价；
  · 这是近似的低成本模型，不是原 1050 维的无损加速。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6
N_SCALAR = 22
PROJ_DIM = 8


class RPScorer(nn.Module):
    def __init__(self, hd=64, n_head=12, hidden=16, emb=8, proj=PROJ_DIM):
        super().__init__()
        self.hd, self.n_head, self.hidden, self.proj = hd, n_head, hidden, proj
        # 固定随机投影：每层一份（层间共享形状，实现上由模块内 buffer 持有）
        P = torch.randn(proj, hd) / (hd ** 0.5)
        self.register_buffer("P", P)
        self.w_main = nn.Linear(proj * 2 + proj * proj, hidden)
        self.sc = nn.Linear(N_SCALAR, hidden)
        self.head_emb = nn.Parameter(torch.randn(n_head, emb) * 0.02)
        self.w1_emb = nn.Linear(emb, hidden)
        self.w1_flag = nn.Linear(1, hidden)
        self.w2 = nn.Linear(hidden, 1)
        nn.init.zeros_(self.w2.weight)      # 零初始化 → 起点等于标准点积
        nn.init.zeros_(self.w2.bias)

    def head_bias(self, layer0):
        b = self.w1_emb(self.head_emb)
        if layer0:
            b = b + self.w1_flag.weight.view(1, -1)
        return b

    def precompute(self, q, k):
        """每 token 一次：(BH,T,64) → (BH,T,8)"""
        return q @ self.P.t(), k @ self.P.t(), None, None

    def forward_chunk(self, pq, pk, _uq, _wk, scal, hb):
        """pq:(BH,Bq,8) pk:(BH,Bk,8) scal:(BH,Bq,Bk,22) hb:(BH,H) → (BH,Bq,Bk)"""
        q4 = pq[:, :, None, :]                      # (BH,Bq,1,8)
        k4 = pk[:, None, :, :]                      # (BH,1,Bk,8)
        inter = (q4.unsqueeze(-1) * k4.unsqueeze(-2)).reshape(
            q4.shape[0], q4.shape[1], pk.shape[1], self.proj * self.proj)
        feat = torch.cat([q4.expand(-1, -1, pk.shape[1], -1),
                          k4.expand(-1, pq.shape[1], -1, -1), inter], dim=-1)
        h = self.w_main(feat) + self.sc(scal) + hb[:, None, None, :]
        return self.w2(F.gelu(h)).squeeze(-1)
