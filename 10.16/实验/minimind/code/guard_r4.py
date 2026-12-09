# -*- coding: utf-8 -*-
"""r=4 官方对齐训练的守护器：从检查点续训，一直跑到总步数用完。

背景
  · 2026-10-23 06:14 Windows 更新重启，进程被杀（stderr 为空）
  · 2026-10-23 20:33 BSOD 0x00000101 CLOCK_WATCHDOG_TIMEOUT
  ⇒ 必须有守护：进程无论怎么死都在 30 秒后带 --resume 重启

续训点：ckpt/r4_aligned.pt（step 1609，140.0M token，best ppl 15.67）
目标  ：9908 步 = 2 epochs × 342M = 862M token（与官方配方一致）
强度  ：B=2 × accum=128 = 87,040 token/优化步（与官方 32×8×340 相同）
        实测 1.81 ktok/s、3.2 GB 显存；剩余约 722M token ≈ 111 小时
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
LOGD = os.path.join(ROOT, "logs")
PY = sys.executable
CKPT = os.path.join(ROOT, "ckpt", "r4_aligned.pt")
OUT = os.path.join(LOGD, "r4_aligned.log")
ERR = os.path.join(LOGD, "r4_aligned.err")
RES = os.path.join("..", "results", "r4_aligned.jsonl")
TOTAL = 9908


def log(m):
    line = "[{}] {}".format(time.strftime("%m-%d %H:%M:%S"), m)
    print(line, flush=True)
    with open(os.path.join(LOGD, "guard_r4.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def step():
    if not os.path.exists(CKPT):
        return -1
    try:
        import torch
        return int(torch.load(CKPT, map_location="cpu", weights_only=False)
                   .get("opt_step", -1))
    except Exception:
        return -2


def finished():
    if os.path.exists(OUT):
        with open(OUT, encoding="utf-8", errors="ignore") as f:
            if "最终 val" in f.read():
                return True
    return step() >= TOTAL


def main():
    open(os.path.join(LOGD, "guard_r4.lock"), "w").write(str(os.getpid()))
    log("r=4 守护启动 PID={}  目标 {} 步；当前 step={}".format(
        os.getpid(), TOTAL, step()))
    cmd = [PY, "official_train.py",
           "--r", "4", "--mlp-bias",
           "--batch", "2", "--accum", "128", "--epochs", "2",
           "--lr", "5e-4", "--clip", "1.0",
           "--eval-tokens", "5e6", "--eval-batches", "120", "--seed", "42",
           "--tag", "r4_aligned", "--out", RES, "--ckpt", CKPT, "--resume"]
    for attempt in range(300):
        if finished():
            log("已完成（step={}），退出".format(step()))
            return
        log("启动第 {} 次（当前 step={}）".format(attempt + 1, step()))
        with open(OUT, "a", encoding="utf-8") as fo, open(ERR, "a", encoding="utf-8") as fe:
            p = subprocess.Popen(cmd, cwd=HERE, stdout=fo, stderr=fe)
            log("PID = {}".format(p.pid))
            p.wait()
        log("退出 rc={}，step={}".format(p.returncode, step()))
        if finished():
            log("已完成")
            return
        time.sleep(30)
    log("重试用尽，放弃")


if __name__ == "__main__":
    main()
