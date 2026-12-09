# -*- coding: utf-8 -*-
"""串行跑完整实验链（一次只占一张 GPU，避免之前那种多进程并发导致的
CUDA illegal memory access）。每个阶段独立捕获异常，失败不影响后续。

用法: python run_all.py <phase...>
  lm20m / lm7m / clssenti / clslcqmc / probe
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable
LOGS = os.path.join(ROOT, "logs")
os.makedirs(LOGS, exist_ok=True)


def sh(cmd, tag):
    log = os.path.join(LOGS, f"_run_{tag}.txt")
    print(f"\n>>> [{time.strftime('%H:%M:%S')}] {tag}: {' '.join(cmd)}", flush=True)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {tag} {' '.join(cmd)}\n")
        f.flush()
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    print(f"<<< [{time.strftime('%H:%M:%S')}] {tag} exit={r.returncode}", flush=True)
    return r.returncode


def main():
    phases = sys.argv[1:] or ["lm20m", "lm7m", "clssenti", "clslcqmc", "probe"]
    for ph in phases:
        if ph == "lm20m":
            sh([PY, "-u", os.path.join(HERE, "train_lm.py"), "--r-list",
                "1,2,4,8,12,16", "--d", "256", "--blocks", "2", "--tokens",
                "20000000", "--batch", "32", "--block", "128", "--vocab", "1000",
                "--lr", "0.0015", "--log-every", "1000", "--out-dir", LOGS], ph)
        elif ph == "lm7m":
            sh([PY, "-u", os.path.join(HERE, "train_lm.py"), "--r-list",
                "1,2,4,8,12,16", "--d", "256", "--blocks", "2", "--tokens",
                "7000000", "--batch", "32", "--block", "128", "--vocab", "1000",
                "--lr", "0.0015", "--log-every", "1000", "--out-dir", LOGS], ph)
        elif ph.startswith("cls"):
            task = "senti" if ph == "clssenti" else "lcqmc"
            sh([PY, "-u", os.path.join(HERE, "train_cls.py"), "--task", task,
                "--r-list", "1,2,4,8,12,16", "--d", "256", "--blocks", "2",
                "--steps", "800", "--batch", "32", "--block", "128", "--vocab",
                "3000", "--lr", "0.0015", "--eval-every", "100",
                "--out-dir", LOGS], ph)
        elif ph == "probe":
            cks = sorted([os.path.join(HERE, "..", "checkpoints", z)
                          for z in os.listdir(os.path.join(ROOT, "checkpoints"))
                          if z.endswith(".pt") and z.startswith("ckpt_cls_")])
            if not cks:
                cks = sorted([os.path.join(LOGS, z) for z in os.listdir(LOGS)
                              if z.endswith(".pt") and z.startswith("ckpt_cls_")])
            for task in ("senti", "lcqmc"):
                sub = [c for c in cks if f"_{task}_" in c]
                if sub:
                    sh([PY, "-u", os.path.join(HERE, "probe.py"), "--task", task,
                        "--ckpt"] + sub, f"{ph}_{task}")
    print("\nALL PHASES DONE", flush=True)


if __name__ == "__main__":
    main()
