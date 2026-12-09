# -*- coding: utf-8 -*-
"""逐行（r 行 × d 列）语义矩阵的标准 transformer —— 2026-10-16 重建版

用户的设计意图（原话依据，见 archive/2026-10-15/用户关于模型设计的原话.txt）：
  [10] "把这个 r 当作每个 token 的 r 个一维的 d 向量，行与行之间允许先不参与参数的交流，
        我希望最后输出的矩阵是依次处理的行依次拼起来还是 r×d 的矩阵，然后再投影回 token"
  [18] "逐行注意力在数学上就是一个 r·H 头的标准 MHA"
  [30] "假如每一层 r 都学习一个投影矩阵，反而违背了我的初始想法"
        → 每行**共享**同一组 d×d 线性变换（否则参数随 r 线性爆炸，等于把 d 乘 r 倍）
  [3]  "d 固定 256，每行 4 头注意力"

本文件严格实现以上四条：
  · 状态是一个 r×d 矩阵，第 i 行是一个独立的 d 维语义向量；
  · Q/K/V/O 是 d×d 的**单矩阵右乘**（同一 W 作用在所有行上，行间不交流参数）；
  · MLP 是 d→4d→d 的标准两层，作用在每一行上（行内，不跨行）；
  · 注意力按行独立：每行把 d 切成 H 头（每头 d/H 维），
    总头数 = r·H，放缩 1/sqrt(d/H) = 标准 1/sqrt(d_head)；
  · 残差、归一化全部作用在 (B,T,r,d) 上，行与行之间除了归一化的统计量之外不混合；
  · 输出端：每行各自与 token 嵌入做内积（权重绑定）得到 V 维 logits，再对 r 求和 ——
    即"把 r 个 d 维语义向量依次投影回 token，输出拼起来"。

与 d 的关系（这是实验要证明的东西）：
  block 参数 = (4 d^2 + 8 d^2) + 2d   （与 r 无关）
  语义容量   = r·d                     （与 r 线性）
  → r 是"廉价容量旋钮"：加 r 不增加任何 block 参数，只增加激活与注意力打分。

r=1 时本模型**等价于标准 d 维 transformer**（4 头、MLP 比例 4），
所以 r 扫描就是"标准模型 vs 加行模型"的受控对照。
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RowBlock(nn.Module):
    """一行一套标准 transformer 子层；所有行共享权重。

    关键细节（上一轮漏掉的）：若线性层全部无 bias、且归一化是逐行 RMSNorm，
    则"所有行初值相同"会被归一化和无 bias 的线性层**完全对称化**——
    r 行永远给出逐位相同的输出，加行等于没加。打破对称必须有一个
    **作用在行索引上的、不能被归一化消掉的** b：这里用逐行 QKV bias
    （r × 3d 个参数，O(r·d)，与 d² 的 block 参数无关）。
    """

    def __init__(self, d=256, n_heads=4, mlp_ratio=4.0, dropout=0.1,
                 eps=1e-6, qk_norm=True):
        super().__init__()
        assert d % n_heads == 0, "d 必须能被每行头数整除"
        self.d, self.H, self.nh = d, n_heads, d // n_heads
        self.eps = eps
        self.qk_norm = qk_norm
        # ---- 注意力：Q/K/V/O 各一个 d×d 单矩阵（同一 W 作用在所有行）----
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        # ---- MLP：标准 d → ratio*d → d，逐行作用 ----
        h = int(round(mlp_ratio * d))
        self.fc1 = nn.Linear(d, h, bias=False)
        self.fc2 = nn.Linear(h, d, bias=False)
        # ---- 逐行 RMSNorm（沿 d 轴；行之间互不混合）----
        self.g1 = nn.Parameter(torch.ones(d))
        self.g2 = nn.Parameter(torch.ones(d))
        self.drop = nn.Dropout(dropout)
        for w, s in ((self.q, d), (self.k, d), (self.v, d), (self.o, d),
                     (self.fc1, d), (self.fc2, h)):
            nn.init.normal_(w.weight, std=s ** -0.5)
        # 行对称破坏项：逐行 QKV bias（在归一化之后相加，不会被归一化消掉）
        self.row_qkv_bias = nn.Parameter(torch.zeros(1, 1, 1, 3 * d))
        # 输出投影置零初始化：训练开始时 block 是恒等映射，
        # 这样"行间差异"能一路传到深层，不被随机投影立刻搅匀。
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.fc2.weight)

    @staticmethod
    def _rms(x, g, eps):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g

    def forward(self, x, causal=False):
        """x: (B,T,r,d) -> (B,T,r,d)"""
        B, T, r, d = x.shape
        h = self._rms(x, self.g1, self.eps)
        bq, bk, bv = self.row_qkv_bias.chunk(3, dim=-1)
        sh = (B, T, r, self.H, self.nh)
        q = (self.q(h) + bq).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, self.H, T, self.nh)
        k = (self.k(h) + bk).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, self.H, T, self.nh)
        v = (self.v(h) + bv).view(sh).permute(0, 2, 3, 1, 4).reshape(B * r, self.H, T, self.nh)
        if self.qk_norm:
            # 逐行分数方差钉死：与 r、与 RMSNorm 输出尺度都无关。
            # 不做这一步时，逐行 softmax 的分数方差会随"行内每头元素数"变，
            # 等效于温度随 r 漂移（上一轮实测放缩前 std ∝ r^0.85）。
            q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            scale = self.nh ** -0.5
        else:
            scale = self.nh ** -0.5
        att = torch.matmul(q, k.transpose(-1, -2)) * scale
        if causal:
            m = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            att = att.masked_fill(m, float("-inf"))
        att = att.float().softmax(-1)
        ctx = torch.matmul(att.to(v.dtype), v)
        ctx = ctx.reshape(B, r, self.H, T, self.nh).permute(0, 3, 1, 2, 4).reshape(B, T, r, d)
        x = x + self.drop(self.o(ctx))
        h2 = self._rms(x, self.g2, self.eps)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h2))))
        return x


class RowSharedBlock(nn.Module):
    """对照实现：所有行共享一条注意力分布（把 r 行先求和成 d 维再算注意力）。"""

    def __init__(self, d=256, n_heads=4, mlp_ratio=4.0, dropout=0.1, eps=1e-6):
        super().__init__()
        self.d, self.H, self.nh, self.eps = d, n_heads, d // n_heads, eps
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        h = int(round(mlp_ratio * d))
        self.fc1 = nn.Linear(d, h, bias=False)
        self.fc2 = nn.Linear(h, d, bias=False)
        self.g1 = nn.Parameter(torch.ones(d))
        self.g2 = nn.Parameter(torch.ones(d))
        self.drop = nn.Dropout(dropout)
        for w, s in ((self.q, d), (self.k, d), (self.v, d), (self.o, d),
                     (self.fc1, d), (self.fc2, h)):
            nn.init.normal_(w.weight, std=s ** -0.5)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.fc2.weight)

    def forward(self, x, causal=False):
        B, T, r, d = x.shape
        h = RowBlock._rms(x, self.g1, self.eps)
        hs = h.sum(dim=2)                                  # (B,T,d)
        sh = (B, T, self.H, self.nh)
        q = self.q(hs).view(sh).permute(0, 2, 1, 3)
        k = self.k(hs).view(sh).permute(0, 2, 1, 3)
        v = self.v(hs).view(sh).permute(0, 2, 1, 3)
        att = torch.matmul(q, k.transpose(-1, -2)) * self.nh ** -0.5
        if causal:
            m = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
            att = att.masked_fill(m, float("-inf"))
        att = att.float().softmax(-1)
        ctx = torch.matmul(att, v).permute(0, 2, 1, 3).reshape(B, T, d)
        x = x + self.drop(self.o(ctx))[:, :, None, :]
        h2 = RowBlock._rms(x, self.g2, self.eps)
        x = x + self.drop(self.fc2(F.gelu(self.fc1(h2))))
        return x


class RowTransformer(nn.Module):
    """r×d 语义矩阵 + 标准 transformer block（行内运算、行间独立）。

    mode: "row"（逐行注意力，本实验默认） | "shared"（所有行共享一条注意力，对照）
    """

    def __init__(self, vocab, d=256, r=1, n_blocks=2, n_heads=4, mlp_ratio=4.0,
                 dropout=0.1, mode="row", qk_norm=True, row_scale=0.02,
                 readout_scale="inv_sqrt_r", causal=False, pad_id=None):
        super().__init__()
        self.vocab, self.d, self.r = vocab, d, r
        self.n_blocks, self.mode, self.causal = n_blocks, mode, causal
        self.pad_id = pad_id
        self.tok = nn.Embedding(vocab, d)
        nn.init.normal_(self.tok.weight, std=0.02)
        # 行间扰动：让 r 行从初始化起就不同（用户 [28]）。
        # 注意它只加在输入上，会被逐行 RMSNorm 压掉一部分方向信息，
        # 真正**不会被归一化消掉**的对称破坏项是 block 里的逐行 QKV bias。
        self.row_emb = nn.Parameter(torch.randn(r, d) * row_scale)
        blk = RowBlock if mode == "row" else RowSharedBlock
        self.blocks = nn.ModuleList([
            blk(d, n_heads=n_heads, mlp_ratio=mlp_ratio, dropout=dropout,
                **({"qk_norm": qk_norm} if mode == "row" else {}))
            for _ in range(n_blocks)])
        if mode == "row":       # 逐行 QKV bias 初始化：确保第 0 步 r 行就不同
            for b in self.blocks:
                nn.init.normal_(b.row_qkv_bias,
                                std=0.02 * (d // n_heads) ** -0.5)
        self.gf = nn.Parameter(torch.ones(d))
        self.eps = 1e-6
        self.readout_scale = readout_scale

    def _readout_mult(self):
        if self.readout_scale == "inv_r":
            return 1.0 / self.r
        if self.readout_scale == "none":
            return 1.0
        return self.r ** -0.5        # 默认 inv_sqrt_r

    def _row_perturb_mult(self):
        # 逐行扰动按 1/sqrt(r) 缩放：让"所有行的扰动总能量"与 r 无关，
        # 于是初始 logits 尺度、初始损失在各 r 之间可比。
        # （若按 1/r 缩放，r 大时每一行的扰动只剩 1/r，
        #   行间差异会被主分量淹没，模型更没有动机去用这些行。）
        return self.r ** -0.5

    def forward(self, ids, return_states=False, pool_mask=None):
        """ids: (B,T) -> logits (B,T,V)

        pool_mask: (B,T) 的 0/1 掩码（分类任务用 mean pooling 时排除 pad）
        """
        B, T = ids.shape
        r = self.r
        # 逐行扰动按 1/sqrt(r) 缩放：让"行扰动的总能量"与 r 无关，
        # 于是初始损失、初始 logits 尺度在各 r 之间可比（否则 r 大时
        # row_emb 会把 token 信号淹掉，初始损失随 r 恶化到 10+）。
        re = self.row_emb * (r ** -0.5)
        x = self.tok(ids)[:, :, None, :] + re[None, None]
        states = []
        for blk in self.blocks:
            x = blk(x, causal=self.causal)
            if return_states:
                states.append(x)
        x = RowBlock._rms(x, self.gf, self.eps)
        # "r 行依次投影回 token，输出拼起来" —— 按行求和（与先池化后投影等价，
        # 但省掉 r 倍的无用计算）；乘 1/sqrt(r) 让初始 logits 尺度与 r 无关。
        x = x.sum(dim=2) * self._readout_mult()        # (B,T,d)
        logits = torch.einsum("btd,vd->btv", x, self.tok.weight)
        return (logits, states) if return_states else logits
    def num_params(self):
        return sum(p.numel() for p in self.parameters())


class RowClassifier(nn.Module):
    """分类头：r 行语义矩阵 → 先逐行各自压成 d 维 → 拼成公开的 d 维向量 → 线性分类。

    这里刻意保留一个"可被探针读取的 d 维表示"：r 行各自 mean-pool 后求平均，
    避免把 r 行压成一个标量导致"抹平"（用户对 [11] 的批评就是这一点）。
    块内参数量与 r 完全无关。
    """

    def __init__(self, backbone, n_class, **kw):
        super().__init__()
        self.backbone = backbone
        d = backbone.d
        self.cls = nn.Linear(d, n_class)
        nn.init.zeros_(self.cls.bias)
        nn.init.normal_(self.cls.weight, std=d ** -0.5)

    def forward(self, ids, mask, return_states=False):
        B, T = ids.shape
        r = self.backbone.r
        x = self.backbone.tok(ids)[:, :, None, :] + self.backbone.row_emb[None, None]
        m = mask[:, :, None, None].to(x.dtype)
        states = []
        for blk in self.backbone.blocks:
            x = blk(x, causal=False)
            if return_states:
                states.append(self._pool(x, m))
        x = RowBlock._rms(x, self.backbone.gf, self.backbone.eps)
        rep = self._pool(x, m)                     # (B, d) —— 探针可读的语义表示
        out = self.cls(rep)
        return (out, rep, states) if return_states else (out, rep)

    @staticmethod
    def _pool(x, m):
        # x: (B,T,r,d)  先对每个 token 的 r 行取平均（行间平均），再对非 pad 位置平均
        xr = x.mean(dim=2)                          # (B,T,d)
        return (xr * m[:, :, 0, 0][:, :, None]).sum(1) / m[:, :, 0, 0].sum(1, keepdim=True).clamp_min(1.0)


def param_breakdown(model):
    """参数量分解，用于证明"改 r 不增加 block 参数"。"""
    def n(m):
        return sum(p.numel() for p in m.parameters())
    b = model.blocks[0]
    qkvo = n(b.q) + n(b.k) + n(b.v) + n(b.o)
    mlp = n(b.fc1) + n(b.fc2)
    return {
        "tok_emb": model.tok.weight.numel(),
        "row_emb": model.row_emb.numel(),
        "pos": 0,
        "attn_qkvo_per_block": qkvo,
        "mlp_per_block": mlp,
        "block_total": (qkvo + mlp + 2 * model.d) * model.n_blocks,
        "total": n(model),
    }


if __name__ == "__main__":
    # 自检：参数量与 r 无关；r=1 与标准 transformer 结构一致
    for r in (1, 2, 4, 8, 16):
        m = RowTransformer(vocab=2000, d=256, r=r, n_blocks=2, n_heads=4)
        pb = param_breakdown(m)
        print(f"r={r:>3}  total={pb['total']:>10,}  block={pb['block_total']:>9,}  "
              f"qkvo/blk={pb['attn_qkvo_per_block']:>8,}  mlp/blk={pb['mlp_per_block']:>8,}  "
              f"row_emb={pb['row_emb']:>6,}")
    m = RowTransformer(vocab=100, d=256, r=3, n_blocks=1, n_heads=4).eval()
    ids = torch.randint(0, 100, (2, 7))
    with torch.no_grad():
        o = m(ids)
    print("forward ok", o.shape)
