# -*- coding: utf-8 -*-
"""数值核对 + 英文图重绘（只读工作区日志，输出写入本文件夹）。"""
import os, re, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = r"C:\Users\34318\Desktop\稀疏宽度投稿\06_数据与日志"
TOK_PER_STEP = 87040

# ---------- 1. 参数 / MAC 推导 ----------
def proj_mac(d, n_heads, n_kv, hd):
    return d*(n_heads*hd) + 2*d*(n_kv*hd) + (n_heads*hd)*d
def attn_mac(d, L):
    return 2*L*d
def mlp_mac(d, inter):
    return 3*d*inter

L = 340
base = proj_mac(512,8,2,64) + attn_mac(512,L) + mlp_mac(512,1408)
laned = (2*proj_mac(512,8,2,64)          # intra-token projections (2 lanes)
         + 2*(2*2*512)                  # intra-token scores: 2 matmuls * S=2 * d, per lane *2
         + 2*proj_mac(512,8,2,64)       # context projections (2 lanes)
         + 2*attn_mac(512,L)            # context scores (2 lanes)
         + 2*mlp_mac(512,1408))         # shared MLP applied per lane
dense = proj_mac(1024,16,4,64) + attn_mac(1024,L) + mlp_mac(1024,2816)

P_base, P_laned, P_dense = 25829888, 44852224, 96748544
print("=== 参数比 ===")
print(f"laned/base = {P_laned/P_base:.4f}  dense/base = {P_dense/P_base:.4f}  laned/dense = {P_laned/P_dense:.4f}")
print("=== 每 token 每层 MAC（L=340, 1 MAC=1 multiply-add）===")
print(f"base  = {base:,}  ({base/1e6:.2f}M)")
print(f"laned = {laned:,}  ({laned/1e6:.2f}M)")
print(f"dense = {dense:,}  ({dense/1e6:.2f}M)")
print(f"laned/base = {laned/base:.3f}  dense/base = {dense/base:.3f}  laned/dense = {laned/dense:.3f}")
print(f"base FLOPs(2xMAC) = {2*base/1e6:.2f}M  <- 论文表中的 6.4M 约等于此值")

# ---------- 2. 损失统计 ----------
b = np.array([2.0432,2.0444,2.0370]); s = np.array([2.0005,2.0012,2.0116])
d = s-b
print("\n=== 损失 ===")
print(f"base mean {b.mean():.4f}  pop-std {b.std(ddof=0):.4f}  sample-std {b.std(ddof=1):.4f}")
print(f"laned mean {s.mean():.4f}  pop-std {s.std(ddof=0):.4f}  sample-std {s.std(ddof=1):.4f}")
print(f"paired {d}  mean {d.mean():.4f}  pop-std {d.std(ddof=0):.4f}  sample-std {d.std(ddof=1):.4f}")
t = abs(d.mean())/(d.std(ddof=1)/math.sqrt(3))
p = 1 - t/math.sqrt(t*t+2)   # two-sided, df=2
print(f"paired t(2) = {t:.3f}, two-sided p = {p:.4f}")
print(f"mean/base-std = {abs(d.mean())/b.std(ddof=0):.2f}")
print(f"PPL base {math.exp(b.mean()):.3f}  laned {math.exp(s.mean()):.3f}")
print(f"dense gain {b.mean()-1.8862:.4f}; laned fraction {(b.mean()-s.mean())/(b.mean()-1.8862):.3f}")
print(f"top1 base {np.mean([55.37,55.48,55.58]):.2f}  laned {np.mean([56.07,55.96,55.92]):.2f}")
print(f"wall: laned/dense {0.99/0.78:.3f}  laned/base {0.99/0.51:.3f}  mem laned/dense {8.53/4.57:.2f} laned/base {8.53/2.11:.2f}")

# ---------- 3. 摘要词数 ----------
tex = open(r"C:\Users\34318\Desktop\稀疏宽度投稿\01_T-ETCI投稿\main_ieee.tex", encoding="utf-8").read()
ab = tex.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0]
ab_clean = re.sub(r"\$[^$]*\$", " X ", ab)
ab_clean = re.sub(r"\\[a-zA-Z]+", " ", ab_clean)
words = re.findall(r"[A-Za-z0-9][A-Za-z0-9.\-]*", ab_clean)
print(f"\n=== 摘要词数（约）= {len(words)} ===")

# ---------- 4. 曲线数据 ----------
def vals(fname):
    out=[]
    for line in open(os.path.join(LOGS,fname), encoding="utf-8", errors="ignore"):
        m = re.search(r"step\s+(\d+)\s+VAL\s+([\d.]+)", line)
        if m: out.append((int(m.group(1))*TOK_PER_STEP/1e6, float(m.group(2))))
    return out
runs = {
 "base": [("r1.log",101),("r1_s202.log",202),("r1_s303.log",303)],
 "laned":[("dual_s2.log",101),("sp2_s202.log",202),("sp2_s303.log",303)],
 "dense":[("dense1024_s101.log",101)],
}
data={}
for k,fs in runs.items():
    data[k]=[(seed, vals(f)) for f,seed in fs]
    for seed,v in data[k]:
        print(f"{k} seed{seed}: {len(v)} points; first {v[0]}, last {v[-1]}")

# seed101 gap trajectory
g101 = {x:y for x,y in dict(data["base"])[101]}
l101 = {x:y for x,y in dict(data["laned"])[101]}
gaps = [(x, l101[x]-g101[x]) for x in sorted(g101) if x in l101]
print("seed101 gaps:", [(round(x),round(g,4)) for x,g in gaps])

# ---------- 5. fig_curve_en ----------
plt.rcParams.update({"font.size":11,"font.family":"DejaVu Sans","axes.linewidth":0.8})
fig,ax=plt.subplots(figsize=(6.6,4.0),dpi=200)
colors={"base":"#1f77b4","laned":"#d62728","dense":"#2ca02c"}
labels={"base":"Baseline (d=512)","laned":"Laned (S=2, 2$\\times$512)","dense":"Dense (d=1024)"}
for k in ["base","laned","dense"]:
    for seed,v in data[k]:
        xs=[p[0] for p in v]; ys=[p[1] for p in v]
        if seed==101:
            ax.plot(xs,ys,"-o",color=colors[k],ms=4,lw=1.8,label=labels[k],zorder=3)
        else:
            ax.plot(xs,ys,"-o",color=colors[k],ms=3,lw=1.0,alpha=0.35,zorder=2)
ax.set_xlabel("Training tokens (millions)")
ax.set_ylabel("Validation loss (nats)")
ax.set_xlim(0,900); ax.set_ylim(1.85,2.7)
ax.grid(True,alpha=0.25,lw=0.5)
ax.legend(loc="upper right",framealpha=0.9,fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(HERE,"fig_curve_en.png"))
plt.close(fig)
print("saved fig_curve_en.png")

# ---------- 6. fig_arch_en ----------
fig,ax=plt.subplots(figsize=(6.8,8.6),dpi=200)
ax.set_xlim(0,10); ax.set_ylim(0,13); ax.axis("off")
def box(x,y,w,h,text,fc,ec,fs=9.5,weight="normal"):
    p=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.06,rounding_size=0.12",
                     fc=fc,ec=ec,lw=1.2)
    ax.add_patch(p)
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fs,weight=weight,linespacing=1.35)
def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=14,lw=1.3,color="#333333"))

box(1.0,12.0,8.0,0.75,"Token id  $\\rightarrow$  Embedding ($V{=}6400$, $S{\\cdot}d{=}1024$)  $\\rightarrow$  reshape $(S{=}2,\\,d{=}512$)",
    "#eef3fb","#3b6fb6",9.5,"bold")
arrow(5,12.0,5,11.55)
# block container
cont=FancyBboxPatch((0.7,5.15),8.6,6.45,boxstyle="round,pad=0.05,rounding_size=0.15",
                    fc="#fbfbfd",ec="#888888",lw=1.4,ls="--")
ax.add_patch(cont)
ax.text(9.15,11.35,"$\\times\\,8$ blocks",ha="right",va="center",fontsize=10,weight="bold",color="#555555")
box(1.1,9.7,7.8,1.5,"① Intra-token attention  (length $S{=}2$, no causal mask)\nper-lane $W_q,W_k,W_v,W_o$; lanes of the same token attend to each other",
    "#e8f0fe","#3b6fb6",9.3)
arrow(5,9.7,5,9.35)
box(1.1,7.85,7.8,1.5,"② Context attention  (causal, RoPE, grouped-query)\nper-lane $W_q,W_k,W_v,W_o$; each lane attends only to its own history",
    "#e6f4ea","#2e8b57",9.3)
arrow(5,7.85,5,7.5)
box(1.1,6.0,7.8,1.5,"③ Shared SwiGLU MLP  ($d\\rightarrow1408\\rightarrow d$)\none set of weights, applied to each lane independently",
    "#fdeee0","#d2691e",9.3)
ax.text(5,5.55,"each sublayer: pre-LN (RMS over full $S{\\cdot}d$) + residual; no gates",
        ha="center",va="center",fontsize=8.6,color="#666666",style="italic")
arrow(5,5.15,5,2.95)
box(1.0,1.9,8.0,1.05,"Concat lanes $\\rightarrow S{\\cdot}d{=}1024$  $\\rightarrow$  RMSNorm (full vector)\n$\\rightarrow$  tied embedding  $\\rightarrow$  logits $\\times\\,1/S$",
    "#eef3fb","#3b6fb6",9.3,"bold")
box(1.0,0.55,8.0,1.0,"Lanes mix only within a token (①); attention histories stay separate;\nMLP parameters do not grow with $S$.",
    "#f6f6f6","#999999",8.8)
fig.tight_layout()
fig.savefig(os.path.join(HERE,"fig_arch_en.png"))
plt.close(fig)
print("saved fig_arch_en.png")