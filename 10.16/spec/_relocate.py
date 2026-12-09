# -*- coding: utf-8 -*-
"""把我在 人工队/ 里新增的东西搬回我的工作区 10.16/spec/，并恢复 人工队/ 为交付态。

人工队/ 是用户手动排查专用的，我只该交付、不该在里面工作。
"""
import os
import shutil

ROOT = r"C:\Users\34318\Desktop\embedding is all you need"
SRC = os.path.join(ROOT, "人工队")
DST = os.path.join(ROOT, "10.16", "spec")

# 我新增的代码/脚本（相对 人工队 的路径）
MINE_FILES = [
    "models/rowmodel_spec.py",
    "tests/verify_spec.py",
    "tests/verify_row_init.py",
    "tests/audit_code_review.py",
    "train/train_spec.py",
    "train/train_thuc.py",
    "train/train_long.py",
    "train/corpora_thuc.py",
    "train/dl_thuc.py",
    "train/clean_thuc.py",
    "train/plot_curve_png.py",
    "train/plot_curve.py",
    "train/save_good_result.py",
    "data/thuc_clean.jsonl",
]
MINE_DIRS = [
    "data/THUCNews",
    "results/GOOD_存档_std_vs_mat",
]
# 我新增的 results / logs 文件（前缀匹配）
MINE_RESULTS_PREFIX = ("train_long", "train_thuc", "train_spec", "_smoke", "final_cmp",
                       "crossmix", "rowmix3d", "cross_attn")
MINE_LOGS_PREFIX = ("_long_", "_thuc_", "_dl_", "_smoke", "_final_cmp", "_crossmix",
                    "_rowmix3d", "_cross_attn", "_verify_readout")


def ensure(p):
    os.makedirs(os.path.dirname(p), exist_ok=True)


def main():
    os.makedirs(DST, exist_ok=True)
    moved, skipped = [], []

    for rel in MINE_FILES:
        s = os.path.join(SRC, rel)
        d = os.path.join(DST, rel)
        if os.path.exists(s):
            ensure(d)
            shutil.move(s, d)
            moved.append(rel)
        else:
            skipped.append(rel)

    for rel in MINE_DIRS:
        s = os.path.join(SRC, rel)
        d = os.path.join(DST, rel)
        if os.path.isdir(s):
            ensure(os.path.join(d, "x"))
            if os.path.isdir(d):
                shutil.rmtree(d)
            shutil.move(s, d)
            moved.append(rel + "/")

    for sub, prefixes in (("results", MINE_RESULTS_PREFIX),
                          ("logs", MINE_LOGS_PREFIX)):
        d0 = os.path.join(SRC, sub)
        if not os.path.isdir(d0):
            continue
        for f in os.listdir(d0):
            if f.startswith(prefixes):
                s = os.path.join(d0, f)
                d = os.path.join(DST, sub, f)
                ensure(d)
                shutil.move(s, d)
                moved.append(f"{sub}/{f}")

    # 清掉 人工队 里的 __pycache__（我跑过，会留垃圾）
    for sub in ("models", "train", "tests"):
        pc = os.path.join(SRC, sub, "__pycache__")
        if os.path.isdir(pc):
            shutil.rmtree(pc)

    # corpora.py 是交付给用户的依赖 —— **复制**一份到我的区，不动他的
    s = os.path.join(SRC, "train", "corpora.py")
    if os.path.exists(s):
        d = os.path.join(DST, "train", "corpora.py")
        ensure(d)
        shutil.copy2(s, d)
        moved.append("train/corpora.py (复制，人工队 保留原件)")

    print(f"搬走 {len(moved)} 项 -> {DST}")
    for m in moved:
        print("   ", m)
    if skipped:
        print("未找到（跳过）:", skipped)


if __name__ == "__main__":
    main()
