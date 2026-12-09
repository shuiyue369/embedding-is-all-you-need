# -*- coding: utf-8 -*-
"""10B 主实验报告：曲线、逐周期表、三方对比、重启代价、逐层诊断。"""
import json, os, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

for cand in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
             "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"):
    if os.path.exists(cand):
        fm.fontManager.addfont(cand)
        plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "WenQuanYi Micro Hei"]
        break
plt.rcParams["axes.unicode_minus"] = False

RES = "/root/exp/results"
OUT = os.path.join(RES, "report10B")
os.makedirs(OUT, exist_ok=True)
CYC = 1908

# 外部参照（实测/官方日志）
REF = [
    ("llm.c 复现（标准 GPT-2，官方单余弦）", 3.2583, "官方日志 step 19560"),
    ("本实验 ①（γ=0.3 + 10 段短余弦）", 3.3245, "本机实测"),
    ("OpenAI 官方 GPT-2 124M", 3.4554, "本机实测（同一批窗口）"),
]

def load(p):
    rows = []
    for l in open(p, encoding="utf-8"):
        l = l.strip()
        if l:
            rows.append(json.loads(l))
    return rows

rows = load(os.path.join(RES, "r4rn_full.jsonl"))
ev = sorted([z for z in rows if not z.get("final") and z.get("row_effrank") is not None],
            key=lambda z: z["step"])
finals = sorted([z for z in rows if z.get("final")], key=lambda z: z["tokens"])
diag = json.load(open(os.path.join(RES, "diag_cycle10.json"), encoding="utf-8"))

# ---------------- 图 1：val 曲线 ----------------
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
tk = [z["tokens"] / 1e9 for z in ev]
vl = [z["val_loss"] for z in ev]
ax[0].plot(tk, vl, lw=0.7, color="#1f77b4", label="本实验 ①（10 段短余弦）")
for i in range(1, 11):
    ax[0].axvline(i, color="gray", ls=":", lw=0.7, alpha=0.6)
ax[0].axhline(3.2583, color="crimson", ls="--", lw=1.2, label="llm.c 3.2583")
ax[0].axhline(3.4554, color="green", ls="-.", lw=1.2, label="OpenAI GPT-2 3.4554")
ax[0].set_xlabel("token（B）"); ax[0].set_ylabel("验证 loss")
ax[0].set_title("验证 loss 曲线（竖虚线=每 1B 的重启点）")
ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)

rk = [z["row_effrank"] for z in ev]
ax[1].plot(tk, rk, lw=0.7, color="#d62728")
for i in range(1, 11):
    ax[1].axvline(i, color="gray", ls=":", lw=0.7, alpha=0.6)
ax[1].set_xlabel("token（B）"); ax[1].set_ylabel("行有效秩（ln_f 之后）")
ax[1].set_title("行有效秩：每次重启都被压下去再长回来")
ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig10_val_rank.png"), dpi=130); plt.close()

# ---------------- 图 2：重启回收代价 ----------------
ends = {}
for z in ev:
    c = (z["step"] - 1) // CYC + 1
    ends[c] = z
rec = []
for c in range(2, 11):
    prev = ends.get(c - 1)
    sel = [z for z in ev if (z["step"] - 1) // CYC + 1 == c]
    if not prev or len(sel) < 3:
        continue
    hit = next((z for z in sel if z["val_loss"] < prev["val_loss"]), None)
    frac = (hit["step"] - sel[0]["step"]) / CYC if hit else 1.0
    rec.append((c, frac * 100))
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.bar([str(c) for c, _ in rec], [f for _, f in rec], color="#ff7f0e")
ax.set_xlabel("周期"); ax.set_ylabel("用于「补回上周期水平」的步数占比 (%)")
ax.set_title("重启代价：越往后越接近 100%")
ax.set_ylim(0, 105); ax.grid(alpha=0.3, axis="y")
for i, (c, f) in enumerate(rec):
    ax.text(i, f + 1.5, f"{f:.0f}%", ha="center", fontsize=8)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig10_restart_cost.png"), dpi=130); plt.close()

# ---------------- 图 3：逐层诊断 ----------------
ly = diag.get("layers", [])
if ly:
    names = ["in"] + [f"b{i}" for i in range(len(ly) - 1)]
    rk2 = [z["effrank"] for z in ly]
    vr = [z["var_ratio"] for z in ly]
    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.plot(names, rk2, "o-", color="#2ca02c", label="行有效秩")
    ax1.set_ylabel("行有效秩"); ax1.set_ylim(1, 4)
    ax2 = ax1.twinx()
    ax2.plot(names, vr, "s--", color="#9467bd", label="行变异占比")
    ax2.set_ylabel("行变异占比")
    ax1.set_title("① 的逐层行分化（行变异恒为 28.7% = γ=0.3 的指纹）")
    ax1.grid(alpha=0.3); ax1.tick_params(axis="x", rotation=45)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig10_layers.png"), dpi=130); plt.close()

# ---------------- 图 4：三方对比 ----------------
fig, ax = plt.subplots(figsize=(7, 3.8))
nm = [r[0] for r in REF]; vv = [r[1] for r in REF]
cols = ["crimson", "#1f77b4", "green"]
ax.barh(nm, vv, color=cols)
for i, v in enumerate(vv):
    ax.text(v + 0.005, i, f"{v:.4f}  (ppl {math.exp(v):.1f})", va="center", fontsize=9)
ax.set_xlim(3.0, 3.62); ax.invert_yaxis()
ax.set_xlabel("验证 loss（同一 FineWeb val 文件）")
ax.set_title("10B token 预算下的三方对比")
ax.grid(alpha=0.3, axis="x")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig10_compare.png"), dpi=130); plt.close()

# ---------------- markdown ----------------
L = []
A = L.append
A("# FineWeb-10B · r=4 矩阵语义模型（原架构变体）训练报告\n")
A("## 0  结论摘要\n")
A(f"- 本实验①：10.003B token，**val 3.3245 / ppl 27.78**，行有效秩（ln_f 后）2.79")
A(f"- 同一验证文件、同一批 655,360 token 上：llm.c 复现 3.2583、OpenAI 官方 GPT-2 124M 3.4554")
A(f"- **比官方 GPT-2 好 0.131（ppl −12.3%），比 llm.c 差 0.066（ppl +6.8%）**")
A(f"- 与 llm.c 的 token 预算基本相同（10.003B vs 9.889B，我们多 1.15%），")
A("  因此差距不是数据量，而是**训练排程**：我们用 10 段 1908 步的短余弦（9 次重启），官方是一条 19080 步长余弦\n")

A("## 1  训练配置\n")
A("| 项目 | 本实验① | llm.c 官方 |")
A("|---|---|---|")
A("| 架构 | r=4 矩阵语义（γ=0.3 行归一化变体） | 标准 GPT-2 |")
A("| 参数量 | 124,774,659 | 124,439,808 |")
A("| 每步 token | 524,288 | 524,288 |")
A("| 步数 | 19,080 | 18,865 |")
A("| 总 token | 10.003B | 9.889B |")
A("| 峰值 LR | 6e-4（1–5 周期）/ 3e-4（6–7）/ 1.5e-4（8）/ 3e-4（末段） | 6e-4 |")
A("| LR 形状 | **10 段短余弦，9 次重启** | **1 条长余弦** |")
A("| warmup | 50 | 700 |")
A("| 退火终点 | 0 | 0 |")
A("| betas / wd / clip | (0.9,0.95) / 0.1 / 1.0 | 同 |")
A("| dtype | bf16 | bf16 |")
A("| 硬件 | 2×RTX 4090 | 8×A100 |")
A("")

A("## 2  三方对比（同一验证文件）\n")
A("| 模型 | 验证 loss | ppl | 来源 |")
A("|---|---|---|---|")
for n, v, s in REF:
    A(f"| {n} | **{v:.4f}** | {math.exp(v):.2f} | {s} |")
A("")
A("![三方对比](fig10_compare.png)\n")

A("## 3  逐周期结果\n")
A("| 周期 | token | 验证 loss | ppl | 行秩(ln_f后) | 相对上周期 |")
A("|---|---|---|---|---|---|")
prev = None
for z in finals:
    d = "" if prev is None else f"{z['val_loss']-prev:+.4f}"
    A(f"| {len([q for q in finals if q['tokens']<=z['tokens']])} | {z['tokens']/1e9:.3f}B | {z['val_loss']:.4f} | {z['ppl']:.2f} | — | {d} |")
    prev = z["val_loss"]
A("")
A("![loss 与行秩曲线](fig10_val_rank.png)\n")

A("## 4  重启的代价（核心发现）\n")
A("每个周期开头 LR 回到峰值，把已学到的行结构打散，必须先「补回上一周期末的水平」才开始净进步：\n")
A("| 周期 | 用于补回的步数占比 |")
A("|---|---|")
for c, f in rec:
    A(f"| {c} | {f:.0f}% |")
A("")
A("![重启代价](fig10_restart_cost.png)\n")
A("越往后越接近 100%：到周期 8–10，几乎**整个周期**都在补回，净进步接近 0。\n")

A("## 5  机制诊断（step 19080）\n")
A("| 位置 | 行有效秩 | 行间余弦 | 行变异占比 |")
A("|---|---|---|---|")
A(f"| 输入(row_emb 后) | {ly[0]['effrank']:.3f} | {ly[0]['cos']:.4f} | {ly[0]['var_ratio']*100:.1f}% |")
for i, z in enumerate(ly[1:]):
    A(f"| block {i} | {z['effrank']:.3f} | {z['cos']:.4f} | {z['var_ratio']*100:.1f}% |")
A("")
A(f"- 行参数退化（清零 row_emb/bq/bk/bv/Bp/n1g/n2g/gate）：loss {diag['loss_raw']:.4f} → {diag['loss_degenerate']:.4f}，**贡献 {diag['loss_raw']-diag['loss_degenerate']:+.4f} nat**")
A("- 行变异占比在 12 层**恒为 28.7%**：这是 γ=0.3 行归一化机制的直接指纹（把行偏差的相对 RMS 硬钉在常数），")
A("  说明本实验的行结构强度被该机制主导，**不能代表原架构的自然行为**")
A("- 行有效秩在 block 内部只有 ~1.84；2.79 是 ln_f 之后的口径（ln_f 逐行归一化会抬高该指标）\n")
A("![逐层诊断](fig10_layers.png)\n")

A("## 6  与公开复现的关系（合规声明）\n")
A("- llm.c 正文写的是「about 3.29」，但**其训练日志中真实的 val loss 是 3.258295**（step 19560）。本报告一律使用 3.2583")
A("- 本实验①**没有**低于 3.2583，也**没有**低于 3.29，因此不得宣称「超过公开复现」")
A("- 可宣称的事实：**在同一验证文件上优于 OpenAI 官方 GPT-2 124M（3.4554 → 3.3245）**")
A("- 超参变更记录：峰值 LR 分段（6e-4/3e-4/1.5e-4/3e-4）、10 段短余弦、warmup 50、γ=0.3 行归一化\n")

A("## 7  下一步\n")
A("原架构（去掉 γ=0.3、补 MLP 每行偏置、B 单位阵初始化）+ 官方单余弦排程（6e-4→0，warmup 700），")
A("从零重训 19080 步，用于隔离「架构 vs 排程」两个变量。\n")

md = "\n".join(L)
open(os.path.join(OUT, "report10B.md"), "w", encoding="utf-8").write(md)
print("  已写", os.path.join(OUT, "report10B.md"))
for f in sorted(os.listdir(OUT)):
    print("   ", f, os.path.getsize(os.path.join(OUT, f)), "B")
