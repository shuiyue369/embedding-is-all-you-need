# -*- coding: utf-8 -*-
"""接力器：等 r4_full 训练结束，自动启动 r1_full（同 342M token 预算）。

为什么需要：r4_full 要跑约 28.7 小时，跑完是深夜/凌晨。
用户要求"跑完之后 r=1 的全量也跑一下，训练数据大小要一样"，
所以两个 run 的预算都必须是 342,000,000 token。

判定方式：轮询 logs/r4_full.log，出现 "最佳 val_loss" 即视为结束
（训练脚本收尾时会打印这一行；早停时也会先打印）。
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
LOG = os.path.join(ROOT, "logs", "r4_aligned.log")
OUTLOG = os.path.join(ROOT, "logs", "r1_aligned.log")
ERRLOG = os.path.join(ROOT, "logs", "r1_aligned.err")

PY = sys.executable
TOKENS = "2"                  # 官方 epochs=2
POLL = 60


def done():
    if not os.path.exists(LOG):
        return False
    with open(LOG, encoding="utf-8", errors="ignore") as f:
        return "最佳 val_loss" in f.read()


def main():
    print("[relay] 等待 r4_full 结束…", flush=True)
    t0 = time.time()
    while not done():
        time.sleep(POLL)
        if time.time() - t0 > 60 * 3600:
            print("[relay] 超时 60 小时，放弃", flush=True)
            return
    print("[relay] r4_full 已结束（{:.1f} 分钟），启动 r1_full".format(
        (time.time() - t0) / 60), flush=True)

    cmd = [PY, "official_train.py",
           "--r", "1", "--mlp-bias",
           "--batch", "8", "--accum", "32", "--epochs", TOKENS,
           "--lr", "5e-4", "--clip", "1.0",
           "--eval-tokens", "5e6", "--eval-batches", "200", "--seed", "42",
           "--tag", "r1_aligned",
           "--out", os.path.join("..", "results", "r1_aligned.jsonl"),
           "--ckpt", os.path.join("..", "ckpt", "r1_aligned.pt")]
    print("[relay] " + " ".join(cmd), flush=True)
    with open(OUTLOG, "a", encoding="utf-8") as fo, \
            open(ERRLOG, "a", encoding="utf-8") as fe:
        p = subprocess.Popen(cmd, cwd=HERE, stdout=fo, stderr=fe)
        print("[relay] r1_full PID = {}".format(p.pid), flush=True)
        p.wait()
    print("[relay] r1_full 启动完成并退出（code={}）".format(p.returncode), flush=True)


if __name__ == "__main__":
    main()
