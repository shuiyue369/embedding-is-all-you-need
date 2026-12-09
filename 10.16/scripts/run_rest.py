# -*- coding: utf-8 -*-
"""串行跑完剩余实验（一次只跑一个进程，避免并发导致的 CUDA illegal memory access）。

阶段：
  1. lm20M   : 语言模型 r 扫描（20M token；token:参数 ≈ 10.9:1）
  2. lcqmc   : 句对匹配 r 扫描
  3. probe   : 两个任务的冻结探针
  4. diag    : 行利用诊断
  5. summary : 汇总 + 画图
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(ROOT, "logs")
PY = sys.executable


def sh(cmd, tag):
    log = os.path.join(LOGS, f"_run_{tag}.txt")
    print(f"\n>>> [{time.strftime('%H:%M:%S')}] {tag}", flush=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {tag}\n")
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    print(f"<<< [{time.strftime('%H:%M:%S')}] {tag} exit={r.returncode}", flush=True)
    return r.returncode


def ckpts(prefix):
    return sorted(os.path.join(LOGS, z) for z in os.listdir(LOGS)
                  if z.startswith(prefix) and z.endswith(".pt"))


def main():
    phases = sys.argv[1:] or ["lm", "lcqmc", "probe", "diag", "summary"]
    for ph in phases:
        if ph == "lm":
            sh([PY, "-u", f"{HERE}/train_lm.py", "--r-list", "1,2,4,8,12,16",
                "--d", "256", "--blocks", "2", "--tokens", "20000000",
                "--batch", "32", "--block", "128", "--vocab", "1000",
                "--lr", "0.0015", "--log-every", "2000",
                "--out-dir", LOGS], "lm20M")
        elif ph == "lcqmc":
            sh([PY, "-u", f"{HERE}/train_cls.py", "--task", "lcqmc", "--r-list",
                "1,2,4,8,12,16", "--d", "256", "--blocks", "2", "--steps", "800",
                "--batch", "32", "--block", "128", "--vocab", "3000", "--lr",
                "0.0015", "--eval-every", "100", "--readout-scale", "inv_r",
                "--out-dir", LOGS], "lcqmc")
        elif ph == "probe":
            for task in ("senti", "lcqmc"):
                cks = ckpts(f"ckpt_cls_{task}_")
                if cks:
                    sh([PY, "-u", f"{HERE}/probe.py", "--task", task,
                        "--n-fit", "6000", "--n-eval", "1500", "--ckpt"] + cks,
                       f"probe_{task}")
        elif ph == "diag":
            for task in ("senti", "lcqmc"):
                cks = ckpts(f"ckpt_cls_{task}_")
                if cks:
                    sh([PY, "-u", f"{HERE}/diag_rows.py", "--task", task,
                        "--ckpt"] + cks, f"diag_{task}")
        elif ph == "summary":
            sh([PY, "-u", f"{HERE}/summarize.py"], "summary")
            sh([PY, "-u", f"{HERE}/make_plots.py"], "plots")
    print("\nALL PHASES DONE", flush=True)


if __name__ == "__main__":
    main()
