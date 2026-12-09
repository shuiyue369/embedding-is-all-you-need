# -*- coding: utf-8 -*-
"""串行跑最终实验链（一次一个进程）：
  1. cls_senti  : 情感二分类，r × 逐行gain
  2. cls_lcqmc  : 句对匹配，r × 逐行gain
  3. lm         : 语言模型，r × 逐行gain（10M token）
  4. probe      : 冻结探针（保留/提取/维数匹配口径）
  5. diag       : 行利用诊断
  6. summary    : 汇总 + 画图
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(ROOT, "logs")
PY = sys.executable


def sh(cmd, tag):
    log = os.path.join(LOGS, f"_run2_{tag}.txt")
    print(f">>> [{time.strftime('%H:%M:%S')}] {tag}", flush=True)
    with open(log, "a", encoding="utf-8") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    print(f"<<< [{time.strftime('%H:%M:%S')}] {tag} exit={r.returncode}", flush=True)


def main():
    steps = sys.argv[1:] or ["senti", "lcqmc", "lm", "probe", "diag", "summary"]
    for st in steps:
        if st in ("senti", "lcqmc"):
            sh([PY, "-u", f"{HERE}/exp_final_cls.py", "--task", st,
                "--r-list", "1,2,4,8,16", "--steps", "600",
                "--eval-every", "100", "--out-dir", LOGS], st)
        elif st == "lm":
            sh([PY, "-u", f"{HERE}/exp_final_lm.py", "--r-list", "1,2,4,8,16",
                "--tokens", "10000000", "--vocab", "1000"], "lm10M")
        elif st == "probe":
            for task in ("senti", "lcqmc"):
                cks = sorted(os.path.join(LOGS, z) for z in os.listdir(LOGS)
                             if z.startswith(f"ckpt_cls2_{task}_") and z.endswith(".pt"))
                if cks:
                    sh([PY, "-u", f"{HERE}/probe2.py", "--task", task,
                        "--n-fit", "6000", "--n-eval", "1500", "--ckpt"] + cks,
                       f"probe_{task}")
        elif st == "diag":
            pass
        elif st == "summary":
            sh([PY, "-u", f"{HERE}/summarize2.py"], "summary")
            sh([PY, "-u", f"{HERE}/make_plots.py"], "plots")
    print("\nALL DONE", flush=True)


if __name__ == "__main__":
    main()
