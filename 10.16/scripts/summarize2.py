# -*- coding: utf-8 -*-
"""汇总最终实验：lm_final.jsonl / cls_final.jsonl / probe_final.jsonl → SUMMARY2.md"""
import json
import os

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


def table(rows, cols):
    lines = ["| " + " | ".join(c[0] for c in cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for z in rows:
        cells = []
        for _, k, *f in cols:
            v = z.get(k)
            if v is None:
                cells.append("-")
            else:
                cells.append(f[0].format(v) if f else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    lm = load("lm_final.jsonl")
    cls = load("cls_final.jsonl")
    pr = load("probe_final.jsonl")
    L = ["# 10.16 最终实验汇总（自动生成）\n"]

    if lm:
        L.append("\n## 一、语言模型（诗词，d=256，行共享权重）\n")
        lm.sort(key=lambda z: (z["per_row_gain"], z["r"]))
        cols = [("r", "r", "{:d}"), ("逐行gain", "per_row_gain", "{}"),
                ("语义维度", "sem_dim", "{:,}"), ("参数量", "params", "{:,}"),
                ("tokens", "tokens_seen", "{:,}"), ("tok:par", "token_param_ratio", "{:.2f}"),
                ("train", "train_loss", "{:.4f}"), ("val", "val_loss", "{:.4f}"),
                ("ppl", "val_ppl", "{:.2f}"), ("acc", "val_acc", "{:.4f}"),
                ("行余弦", "row_abs_cos", "{}"), ("行有效秩", "row_eff_rank", "{}"),
                ("逐行logit比", "row_logit_ratio", "{}"), ("秒", "secs", "{:.0f}")]
        L.append(table(lm, cols))
        for pg in (False, True):
            g = [z for z in lm if z["per_row_gain"] == pg]
            if g:
                b = min(g, key=lambda z: z["val_loss"])
                L.append(f"\n- 逐行gain={pg}：val_loss 最优 r = **{b['r']}**"
                         f"（语义维度 {b['sem_dim']}，r/d = {b['r']/b['d']:.4f}）")

    if cls:
        L.append("\n## 二、分类任务（d=256，行共享权重）\n")
        for task in sorted(set(z["task"] for z in cls)):
            g = sorted([z for z in cls if z["task"] == task],
                       key=lambda z: (z["per_row_gain"], z["r"]))
            L.append(f"\n### {task}\n")
            cols = [("r", "r", "{:d}"), ("逐行gain", "per_row_gain", "{}"),
                    ("参数量", "params", "{:,}"), ("tok:par", "token_param_ratio", "{:.2f}"),
                    ("test(末轮)", "test_acc_last", "{:.4f}"),
                    ("test(选优)", "test_acc_best", "{:.4f}"),
                    ("val(末轮)", "val_acc_last", "{:.4f}"),
                    ("best_ep", "best_epoch", "{}"),
                    ("逐行acc(测试)", "rowwise_test_acc", "{}"),
                    ("秒", "secs", "{:.0f}")]
            L.append(table(g, cols))
            for pg in (False, True):
                gg = [z for z in g if z["per_row_gain"] == pg]
                if gg:
                    b = max(gg, key=lambda z: z["test_acc_last"])
                    L.append(f"\n- 逐行gain={pg}：test_acc(末轮) 最优 r = **{b['r']}**"
                             f"（{b['test_acc_last']:.4f}，r/d = {b['r']/b['d']:.4f}）")

    if pr:
        L.append("\n## 三、冻结探针（训练集拟合 / 验证集评估）\n")
        L.append("| 检查点 | r | 逐行gain | 层 | tok(mean) | tok(concat) | "
                 "tok(白化d) | lab(mean) | lab(concat) |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for z in pr:
            for i, e in enumerate(z["layers"]):
                L.append(f"| {z['ckpt']} | {z['r']} | {z['per_row_gain']} | {i} | "
                         f"{e.get('tok_mean','-')} | {e.get('tok_concat','-')} | "
                         f"{e.get('tok_white_d','-')} | {e.get('lab_mean','-')} | "
                         f"{e.get('lab_concat','-')} |")

    txt = "\n".join(L) + "\n"
    p = os.path.join(RES, "SUMMARY2.md")
    open(p, "w", encoding="utf-8").write(txt)
    print(txt)
    print("saved", p)


if __name__ == "__main__":
    main()
