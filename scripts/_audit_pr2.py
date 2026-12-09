# -*- coding: utf-8 -*-
"""决定性检验：16x64 表示（单位置秩 <=16）的 token 云，PR 怎么可能 == 465？
在一个真实的 16x64 检查点上做逐步数值实验。"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
CKPT = os.path.join(os.path.dirname(HERE), "checkpoints",
                    "ckpt_s2k_matsingle_d64.pt")

from cls_understanding import CLSModel  # noqa

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
arch, V = ck["arch"], len(ck["vocab"])
m = CLSModel(V, 2, "matrix", emb_rank=arch["emb_rank"], dropout=0.0,
             max_len=arch["max_len"], heads=arch["heads"],
             norm=arch["norm"], mlp=arch["mlp"], n_blocks=arch["blocks"],
             shape=tuple(arch["shape"]), maps=arch["maps"],
             linear=arch["linear"], learn_temp=arch.get("temp", False))
m.load_state_dict(ck["best_state"])
m.eval()

torch.manual_seed(0)
ids = torch.randint(3, V, (64, 128))
mask = torch.zeros(64, 128, dtype=torch.bool)
feats = []
h = m.blocks[-1].register_forward_hook(lambda mo, i, o: feats.append(o.detach()))
with torch.no_grad():
    m(ids, mask)
h.remove()
R = feats[0]                      # (64,128,16,64)  <- 第二个 block 的输出
tok = R[~mask].float()            # (8192,16,64)
print(f"token 表示: {tuple(tok.shape)}")

# 1) 单位置秩
sv1 = torch.linalg.svdvals(tok[0])
print(f"\n[1] 单个 16x64 表示的奇异值 ({len(sv1)} 个, 上限 min(16,64)=16):")
print("    ", [f"{v:.4e}" for v in sv1])
print(f"    非零(>1e-10*max)个数 = {int((sv1 > 1e-10*sv1[0]).sum())}")

# 2) 展开成 (8192,1024) 后的秩
X = tok.reshape(len(tok), -1)
print(f"\n[2] 展开后 X: {tuple(X.shape)}")
print(f"    matrix_rank(X)            = {torch.linalg.matrix_rank(X).item()}")
print(f"    matrix_rank(X - mean)     = "
      f"{torch.linalg.matrix_rank(X - X.mean(0, keepdim=True)).item()}")

# 3) 中心化后协方差的奇异值谱
Xc = X - X.mean(0, keepdim=True)
sv = torch.linalg.svdvals(Xc)
print(f"\n[3] 中心化后 SVD: {len(sv)} 个奇异值")
print(f"    sv[0]={sv[0]:.4e}  sv[15]={sv[15]:.4e}  sv[16]={sv[16]:.4e}  "
      f"sv[99]={sv[99]:.4e}  sv[500]={sv[500]:.4e}  sv[-1]={sv[-1]:.4e}")
print(f"    ratio sv[16]/sv[0] = {sv[16]/sv[0]:.3e}")
print(f"    前16个 σ² 占能量 = {(sv[:16]**2).sum()/(sv**2).sum()*100:.6f}%")
print(f"    第17个起 σ² 占能量 = {(sv[16:]**2).sum()/(sv**2).sum()*100:.6f}%")
e = sv**2
print(f"    PR = {((sv.sum()**2)/e.sum()).item():.2f}")
print(f"    若只取前16个方向: PR = {((sv[:16].sum()**2)/(sv[:16]**2).sum()).item():.2f}")

# 4) 关键：Xc 到底是不是秩 16？
U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
print(f"\n[4] 手写 SVD: S[15]={S[15]:.4e}  S[16]={S[16]:.4e}  S[17]={S[17]:.4e}")
resid = Xc - (U[:, :16] * S[:16]) @ Vh[:16]
print(f"    用前16个分量重建的残差 Frobenius = {resid.norm():.4e}")
print(f"    Xc 的 Frobenius                    = {Xc.norm():.4e}")
print(f"    残差占比 = {resid.norm()/Xc.norm():.4e}")

# 5) 为什么？检查 X 的行空间：每个 token 是 16x64，其行空间 <=16 维
#    但 1024 维列空间里，X 的秩 = rank of stacked。逐位置秩 16 不代表
#    堆叠后秩 16：不同 token 的行空间不同！堆叠 8192 个不同的 16 维行空间
#    -> 列空间可以到 1024 维。
print("\n[5] 解释检验：'每个 token 秩 16' 不等于 '堆叠后秩 16'")
for k in (1, 2, 4, 8, 16, 64):
    sub = tok[:k].reshape(k, -1)
    r = torch.linalg.matrix_rank(sub - sub.mean(0, keepdim=True)).item()
    print(f"    只用 {k:3d} 个 token: 中心化后秩 = {r}")
print("""    若秩随 token 数单调升到 1024，则不同 token 的 16 维行空间
    互相错开，堆叠后确实张满 1024 维——PR 几百是真实的，
    而不是浮点噪声。""")
