# -*- coding: utf-8 -*-
"""汇总：把 jsonl 结果变成表格 + markdown 报告。不训练、不改数据。"""
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(name):
    p = os.path.join(RES, name)
    out = []
    if os.path.exists(p):
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except Exception:
                    pass
    return out


def dedup(rows, keys=("task", "r", "d", "blocks", "seed", "steps", "lr")):
    seen = {}
    for z in rows:
        k = tuple(z.get(kk) for kk in keys)
        seen[k] = z
    return list(seen.values())


def md_table(recs, cols, fmt):
    head = "| " + " | ".join(c[0] for c in cols) + " |"
    sep = "|" + "|".join(["---"] * len(cols)) + "|"
    lines = [head, sep]
    for z in recs:
        cells = []
        for _, key, *rest in cols:
            v = z.get(key, None)
            f = rest[0] if rest else "{}"
            cells.append(f.format(v) if v is not None else "-")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    lm = dedup(load("lm_sweep.jsonl"))
    cls = dedup(load("cls_sweep.jsonl"))

    out = []
    out.append("# 10.16 实验结果汇总（自动生成）\n")
    out.append(f"共 {len(lm)} 条语言模型记录、{len(cls)} 条分类记录。\n")

    if lm:
        lm.sort(key=lambda z: (z.get("steps", 0), z["r"]))
        out.append("\n## 一、诗词字符级语言模型（d=256，每行 4 头）\n")
        cols = [("r", "r", "{:d}"), ("语义维度", "sem_dim", "{:,}"),
                ("总头数", "total_heads", "{:d}"), ("参数量", "params", "{:,}"),
                ("tokens", "tokens_seen", "{:,}"), ("tok:par", "token_param_ratio", "{:.2f}"),
                ("val_loss", "val_loss", "{:.4f}"), ("ppl", "val_ppl", "{:.2f}"),
                ("acc", "val_acc", "{:.4f}"), ("行有效秩", "row_eff_rank", "{}"),
                ("行间余弦", "row_abs_cos", "{}"), ("秒", "secs", "{:.0f}")]
        # 按 token 预算分组
        groups = {}
        for z in lm:
            groups.setdefault(z["steps"], []).append(z)
        for steps, g in sorted(groups.items()):
            g.sort(key=lambda z: z["r"])
            out.append(f"\n### token 预算 = {g[0]['tokens_seen']:,}"
                       f"（tok:par ≈ {g[0]['token_param_ratio']:.2f}）\n")
            out.append(md_table(g, cols, None))
            best = min(g, key=lambda z: z["val_loss"])
            out.append(f"\n该预算下 val_loss 最低的 r = **{best['r']}**"
                       f"（语义维度 {best['sem_dim']}，r/d = {best['r']/best['d']:.4f}）\n")

    if cls:
        cls.sort(key=lambda z: (z["task"], z["r"]))
        out.append("\n## 二、两个分类任务（d=256，每行 4 头）\n")
        for task in sorted(set(z["task"] for z in cls)):
            g = [z for z in cls if z["task"] == task]
            g.sort(key=lambda z: z["r"])
            out.append(f"\n### {task}\n")
            cols = [("r", "r", "{:d}"), ("参数量", "params", "{:,}"),
                    ("tok:par", "token_param_ratio", "{:.2f}"), ("steps", "steps", "{:d}"),
                    ("test(末轮)", "test_acc_last", "{:.4f}"),
                    ("test(选优)", "test_acc_best", "{:.4f}"),
                    ("best_ep", "best_epoch", "{}"),
                    ("test_loss", "test_loss_last", "{:.4f}")]
            out.append(md_table(g, cols, None))
            best = max(g, key=lambda z: z["test_acc_last"])
            out.append(f"\n该任务 test_acc(末轮) 最高的 r = **{best['r']}**"
                       f"（r/d = {best['r']/best['d']:.4f}）\n")

    probe = load("probe.jsonl")
    if probe:
        out.append("\n## 三、探针（冻结模型 + 线性探针）\n")
        out.append("| 检查点 | r | 层 | token保留(mean) | token保留(concat) | "
                   "token保留(白化到d) | 标签提取(mean) | 标签提取(concat) |")
        out.append("|---|---|---|---|---|---|---|---|")
        for z in probe:
            for L in z["layers"]:
                t, l = L["token_probe"], L["label_probe"]
                out.append(f"| {z['ckpt']} | {z['r']} | {L['layer']} | "
                           f"{t.get('mean','-')} | {t.get('concat','-')} | "
                           f"{t.get('white_d','-')} | {l.get('mean','-')} | "
                           f"{l.get('concat','-')} |")

    txt = "\n".join(out) + "\n"
    p = os.path.join(RES, "SUMMARY.md")
    with open(p, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt)
    print("saved", p)


if __name__ == "__main__":
    main()
