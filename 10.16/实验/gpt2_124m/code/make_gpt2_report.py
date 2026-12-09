# -*- coding: utf-8 -*-
"""出终表终图：r=1 vs r=4 在 FineWeb 上的配对对照。

用法: python3 make_gpt2_report.py [--jsonl-dir /root/exp/results] [--out-dir /root/exp/results]
产出: report_gpt2.md + fig_gpt2_loss.png + fig_gpt2_delta.png
"""
import argparse
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

CJK = "Noto Sans CJK SC"


def setup_font():
    """优先用中文字体，找不到就退回 DejaVu（图上的中文会变方块）。"""
    cands = ["/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"]
    name = None
    for p in cands:
        if os.path.exists(p):
            try:
                font_manager.fontManager.addfont(p)
                name = font_manager.FontProperties(fname=p).get_name()
                break
            except Exception:
                pass
    plt.rcParams["font.family"] = [name] if name else ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return name


def load(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            if not r.get("final"):
                out.append(r)
    return sorted(out, key=lambda z: z["step"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl-dir", default="/root/exp/results")
    ap.add_argument("--out-dir", default="/root/exp/results")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--r4-file", default="r4_full.jsonl",
                    help="用哪个文件当 r=4 一侧（例如 r4rn_full.jsonl）")
    ap.add_argument("--r4-label", default="r=4")
    args = ap.parse_args()

    fam = setup_font()
    print('  绘图字体:', fam)
    r1 = load(os.path.join(args.jsonl_dir, f"r1_{args.tag}.jsonl"))
    r4 = load(os.path.join(args.jsonl_dir, args.r4_file))
    if not r1 or not r4:
        raise SystemExit("数据不足")

    m1 = {z["step"]: z for z in r1}
    pairs = [(z["step"], m1[z["step"]], z) for z in r4 if z["step"] in m1]
    if not pairs:
        raise SystemExit("没有可配对点")

    L = []
    def say(s=""):
        L.append(s)
        print(s)

    say(f"# FineWeb-10B · GPT-2 124M 矩阵语义对照（r=1 vs {args.r4_label}）")
    say()
    say("## 1  训练配置")
    say()
    z = r4[-1]
    say(f"- 参数：r=1 {r1[-1]['params']:,} / r=4 {z['params']:,}"
        f"（+{z['params']-r1[-1]['params']:,}，+{(z['params']/r1[-1]['params']-1)*100:.3f}%）")
    say(f"- 每步 524,288 token，共 {z['step']} 步 = {z['tokens']/1e9:.3f}B token")
    say(f"- bf16 / AdamW(0.9,0.95) / wd 0.1 / clip 1.0 / 峰值 lr 6e-4")
    say("- r=1 与 r=4 读到完全相同的 token 窗口序列（由 seed+step 决定）")
    say()

    say("## 2  终值")
    say()
    a, b = pairs[-1][1], pairs[-1][2]
    say("| 指标 | r=1（GPT-2 基线） | r=4 | Δ |")
    say("|---|---|---|---|")
    say(f"| 验证 loss | {a['val_loss']:.4f} | {b['val_loss']:.4f} | {b['val_loss']-a['val_loss']:+.4f} |")
    say(f"| 验证 ppl | {a['ppl']:.2f} | {b['ppl']:.2f} | {b['ppl']-a['ppl']:+.2f} |")
    say(f"| 训练 loss | {a['train_loss']:.4f} | {b['train_loss']:.4f} | {b['train_loss']-a['train_loss']:+.4f} |")
    say()

    say("## 3  配对曲线")
    say()
    say("| step | tokens | r1 loss | r4 loss | Δloss | r1 ppl | r4 ppl | Δppl | r4 行秩 |")
    say("|---|---|---|---|---|---|---|---|---|")
    for step, x, y in pairs:
        say(f"| {step} | {y['tokens']/1e9:.3f}B | {x['val_loss']:.4f} | {y['val_loss']:.4f} | "
            f"{y['val_loss']-x['val_loss']:+.4f} | {x['ppl']:.2f} | {y['ppl']:.2f} | "
            f"{y['ppl']-x['ppl']:+.2f} | {y.get('row_effrank', 0):.2f} |")
    say()

    dl = [y["val_loss"] - x["val_loss"] for _, x, y in pairs]
    say(f"Δloss：均值 {st.mean(dl):+.4f}，中位 {st.median(dl):+.4f}，"
        f"最小 {min(dl):+.4f}，最大 {max(dl):+.4f}，r=4 更优 "
        f"{sum(1 for v in dl if v < 0)}/{len(dl)} 点")
    say()

    say("## 4  r=4 的行分化（是否塌缩）")
    say()
    say("| step | 行有效秩（上限 4） | 行间余弦 | 行参数范数 |")
    say("|---|---|---|---|")
    for _, _, y in pairs:
        say(f"| {y['step']} | {y.get('row_effrank', 0):.3f} | {y.get('row_cos', 0):.3f} | "
            f"{y.get('row_params_norm', 0):.2f} |")
    say()

    # ---- 图 ----
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    for rows, c, lab in ((r1, "#2C6FA6", "r=1（GPT-2 基线）"), (r4, "#C0504D", "r=4（矩阵语义）")):
        ax.plot([z["tokens"] / 1e9 for z in rows], [z["val_loss"] for z in rows],
                color=c, lw=1.6, label=lab)
    ax.set_xlabel("训练 token (B)")
    ax.set_ylabel("FineWeb 验证 loss")
    ax.set_title("r=1 vs r=4 验证 loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig_gpt2_loss.png"))
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4), dpi=150)
    ax.plot([y["tokens"] / 1e9 for _, _, y in pairs], dl, color="#7030A0", lw=1.6, marker="o", ms=3)
    ax.axhline(0, color="#888888", lw=0.8, ls="--")
    ax.set_xlabel("训练 token (B)")
    ax.set_ylabel("Δ验证 loss（r=4 - r=1）")
    ax.set_title("配对差值（负值 = r=4 更优）")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "fig_gpt2_delta.png"))
    plt.close(fig)

    # ---- 逐层行分化图（读 diag_*.json）
    diags = []
    for fn in sorted(os.listdir(args.jsonl_dir)):
        if fn.startswith("diag_") and fn.endswith(".json"):
            try:
                d = json.load(open(os.path.join(args.jsonl_dir, fn), encoding="utf-8"))
                if d.get("layers"):
                    diags.append(d)
            except Exception:
                pass
    if diags:
        fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
        for d, c in zip(diags, ["#C0504D", "#2C6FA6", "#7F7F7F"]):
            xs = list(range(len(d["layers"])))
            ys = [m["effrank"] for m in d["layers"]]
            core = "" if d.get("param_norms", {}).get("Bp") else " core"
            ax.plot(xs, ys, marker="o", ms=3.5, lw=1.6, color=c,
                    label=f"r={d['r']}{core}  (step {d['step']})")
        ax.axhline(diags[0]["r"], color="#999999", lw=0.8, ls=":")
        ax.set_xlabel("位置（0 = 输入，1..12 = block 输出）")
        ax.set_ylabel("行有效秩（上限 r）")
        ax.set_title("行分化在第一个 block 内塌陷")
        ax.set_xticks(list(range(len(diags[0]["layers"]))))
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, "fig_gpt2_rows.png"))
        plt.close(fig)
        say("图：`fig_gpt2_rows.png`（逐层行有效秩）")

        say()
        say("## 5  机制诊断")
        say()
        for d in diags:
            core = "" if d.get("param_norms", {}).get("Bp") else " core"
            say(f"### r={d['r']}{core}（step {d['step']}）")
            say()
            say("| 位置 | 行有效秩 | 行间余弦 | 行变异占比 |")
            say("|---|---|---|---|")
            for i, m in enumerate(d["layers"]):
                tag = "输入" if i == 0 else f"block {i-1}"
                say(f"| {tag} | {m['effrank']:.3f} | {m['cos']:.4f} | {m['var_ratio']*100:.1f}% |")
            say()
            if d.get("loss_degenerate") is not None:
                say(f"原样 loss {d['loss_raw']:.4f}；行参数退化后 {d['loss_degenerate']:.4f}；"
                    f"行参数贡献 {d['loss_raw']-d['loss_degenerate']:+.4f}")
                say()

    say("图：`fig_gpt2_loss.png`、`fig_gpt2_delta.png`、`fig_gpt2_rows.png`")
    with open(os.path.join(args.out_dir, "report_gpt2.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n  已写", os.path.join(args.out_dir, "report_gpt2.md"))


if __name__ == "__main__":
    main()
