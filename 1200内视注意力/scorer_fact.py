# -*- coding: utf-8 -*-
"""因式分解版内视打分器（C+）

把原始的 1050→32 暴力 MLP 拆成三部分，逐对成本从 ~33,600 降到 ~900 次乘加：

  1. 每 token 预计算：Aq(q), Ak(k)          —— 吸收 q, k, q+k, q-k, q², qn 等可分离项
  2. 低秩双线性交互：(q·u_hr)(k·w_hr) 求和  —— 替代 q⊙k 等高秩交互
  3. 少量逐对标量：距离/统计/二阶历史        —— 22 维，Linear(22,32)

注意：可分离项是等价折叠；把完整的 |q-k|、max、min 换成标量统计**改变了函数族**，
不能声称与原始 1050 维版本完全等价。这一点必须写进报告。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6
F2_DIM = 17
N_EXTRA = 5                      # L1 |q-k|、L2 |q-k|、cos(q,k)、L1 |qn-kn|、|v|
N_SCALAR = F2_DIM + N_EXTRA


class FactScorer(nn.Module):
    def __init__(self, hd=64, n_head=12, hidden=32, emb=8, rank=4):
        super().__init__()
        self.hd, self.n_head, self.hidden, self.rank = hd, n_head, hidden, rank
        # 每 token 折叠项
        self.Aq = nn.Linear(hd, hidden, bias=False)
        self.Ak = nn.Linear(hd, hidden, bias=False)
        # 低秩双线性：(hidden, rank, hd)
        self.U = nn.Parameter(torch.randn(hidden, rank, hd) * 0.02)
        self.W = nn.Parameter(torch.randn(hidden, rank, hd) * 0.02)
        # 逐对标量
        self.sc = nn.Linear(N_SCALAR, hidden)
        # 输出层：零初始化
        self.w2 = nn.Linear(hidden, 1)
        nn.init.zeros_(self.w2.weight)
        nn.init.zeros_(self.w2.bias)
        # head embedding / layer0 flag 折成 hidden 偏置
        self.head_emb = nn.Parameter(torch.randn(n_head, emb) * 0.02)
        self.w1_emb = nn.Linear(emb, hidden)
        self.w1_flag = nn.Linear(1, hidden)

    def head_bias(self, layer0):
        b = self.w1_emb(self.head_emb)
        if layer0:
            b = b + self.w1_flag.weight.view(1, -1)
        return b

    def precompute(self, q, k):
        """每 token 算一次，供所有 token 对复用。q,k:(BH,T,hd)"""
        pq = self.Aq(q)                                   # (BH,T,hidden)
        pk = self.Ak(k)
        uq = torch.einsum("btd,hrd->btrh", q, self.U)     # (BH,T,rank,hidden)
        wk = torch.einsum("btd,hrd->btrh", k, self.W)
        return pq, pk, uq, wk

    def forward_chunk(self, pq, pk, uq, wk, scal, hb):
        """pq:(BH,Bq,H) pk:(BH,Bk,H) uq:(BH,Bq,R,H) wk:(BH,Bk,R,H)
        scal:(BH,Bq,Bk,N_SCALAR) hb:(BH,H) → (BH,Bq,Bk)"""
        h = pq[:, :, None, :] + pk[:, None, :, :]                       # 每 token 折叠项
        h = h + torch.einsum("bqrh,bsrh->bqsh", uq, wk)                 # 低秩双线性
        h = h + self.sc(scal)
        h = h + hb[:, None, None, :]
        return self.w2(F.gelu(h)).squeeze(-1)
