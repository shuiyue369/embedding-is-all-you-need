# -*- coding: utf-8 -*-
"""r=1 官方对齐训练的守护器（低强度版）。

背景：2026-10-23 一天内崩了两次
  · 06:14 Windows 更新强制重启（事件 1074）
  · 20:33 **BSOD 0x00000101 CLOCK_WATCHDOG_TIMEOUT**（硬件/驱动层卡死，dump 已保存）
因此把强度调低：微批 8（约 1.6 GB 显存，实测比微批 4 更快且 GPU 占用更高）、评估更频繁（每 3M token 存一次检查点，
崩了最多丢 20 分钟），并由本进程负责"死了就重启"。

与 r=4 的差异（有意为之）：
  · r=1（只有单行，用于分离"架构贡献"与"配方贡献"）
  · 保留逐行 MLP 偏置（用户要求：偏置与 r 配套，r=1 也加）
  · 有效批次仍是 8×32×340 = 87,040 token，与官方 32×8×340 完全一致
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
CKPT = os.path.join(ROOT, "ckpt", "r1_aligned.pt")
OUT = os.path.join(LOGD, "r1_aligned.log")
ERR = os.path.join(LOGD, "r1_aligned.err")
RES = os.path.join("..", "results", "r1_aligned.jsonl")
TOTAL = 9908


def log(m):
    line = "[{}] {}".format(time.strftime("%m-%d %H:%M:%S"), m)
    print(line, flush=True)
    with open(os.path.join(LOGD, "guard_r1.log"), "a", encoding="utf-8") as f:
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
    return step() >= TOTAL - 1


def main():
    open(os.path.join(LOGD, "guard_r1.lock"), "w").write(str(os.getpid()))
    log("r=1 守护启动 PID={}  预算 862M token / {} 步".format(os.getpid(), TOTAL))
    cmd = [PY, "official_train.py",
           "--r", "1", "--mlp-bias",
           "--batch", "8", "--accum", "32", "--epochs", "2",
           "--lr", "5e-4", "--clip", "1.0",
           "--eval-tokens", "3e6", "--eval-batches", "120", "--seed", "42",
           "--tag", "r1_aligned", "--out", RES, "--ckpt", CKPT, "--resume"]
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
