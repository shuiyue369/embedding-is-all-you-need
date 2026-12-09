# -*- coding: utf-8 -*-
"""守护进程：保证 r=4 官方对齐训练「跑到完成为止」，然后再跑 r=1。

为什么需要：2026-10-23 06:14 Windows 更新（MoUsoCoreWorker.exe）强制重启了机器，
训练进程被直接杀掉（stderr 无任何 traceback，不是 OOM）。
检查点每 5M token 存一次，所以最坏只丢 45 分钟。

本守护做三件事：
  1. 循环启动 official_train.py --resume，进程无论怎么死都重启
  2. 检测「完成」（检查点 opt_step 达到总步数，或日志出现"最终 val"）就退出循环
  3. r=4 完成后自动接着跑 r=1（同配方、同预算）
另外：会把显存/进程状态写进 logs/supervise.log，方便事后排查。
"""
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
LOGD = os.path.join(ROOT, "logs")
PY = sys.executable
LOCK = os.path.join(LOGD, "supervise.lock")

R4_CKPT = os.path.join(ROOT, "ckpt", "r4_aligned.pt")
R1_CKPT = os.path.join(ROOT, "ckpt", "r1_aligned.pt")
TOTAL_STEPS = 9908          # 2 epochs × (1268238 // (2*128)) ... 实际由脚本打印，这里用日志判定兜底


def log(msg):
    line = "[{}] {}".format(time.strftime("%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(os.path.join(LOGD, "supervise.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def ckpt_step(path):
    if not os.path.exists(path):
        return -1
    try:
        import torch
        ck = torch.load(path, map_location="cpu", weights_only=False)
        return int(ck.get("opt_step", -1))
    except Exception:
        return -2      # 文件损坏/正在写


def log_tail_has(path, needle):
    if not os.path.exists(path):
        return False
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return needle in f.read()
    except Exception:
        return False


def run_once(tag, args, ckpt, outlog, errlog, done_needle):
    cmd = [PY, "official_train.py"] + args + ["--resume", "--ckpt", ckpt]
    log("启动 {}  {}".format(tag, " ".join(cmd[1:])))
    with open(outlog, "a", encoding="utf-8") as fo, open(errlog, "a", encoding="utf-8") as fe:
        p = subprocess.Popen(cmd, cwd=HERE, stdout=fo, stderr=fe)
        log("{} PID = {}".format(tag, p.pid))
        p.wait()
    return p.returncode


def supervise(tag, args, ckpt, outlog, errlog, done_needle, expect_total):
    """反复重启直到完成。"""
    for attempt in range(200):
        st = ckpt_step(ckpt)
        if st >= expect_total - 1:
            log("{} 已到 {} 步，视为完成".format(tag, st))
            return True
        if log_tail_has(outlog, done_needle):
            log("{} 日志出现完成标记".format(tag))
            return True
        rc = run_once(tag, args, ckpt, outlog, errlog, done_needle)
        st = ckpt_step(ckpt)
        log("{} 退出 rc={}，当前检查点 step={}".format(tag, rc, st))
        if st >= expect_total - 1 or log_tail_has(outlog, done_needle):
            return True
        log("{} 30 秒后重启（第 {} 次）".format(tag, attempt + 1))
        time.sleep(30)
    log("{} 重试次数用尽，放弃".format(tag))
    return False


def main():
    os.makedirs(LOGD, exist_ok=True)
    # 单实例锁
    if os.path.exists(LOCK):
        try:
            old = int(open(LOCK).read().strip())
            import ctypes
            SYNCHRONIZE = 0x00100000
            h = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, old)
            if h:
                ctypes.windll.kernel32.CloseHandle(h)
                log("已有守护进程在跑（PID {}），本实例退出".format(old))
                return
        except Exception:
            pass
    open(LOCK, "w").write(str(os.getpid()))
    log("守护进程启动 PID={}".format(os.getpid()))

    # ---- r=4 ----
    ok = supervise(
        "r4_aligned",
        ["--r", "4", "--mlp-bias", "--batch", "2", "--accum", "128",
         "--epochs", "2", "--lr", "5e-4", "--clip", "1.0",
         "--eval-tokens", "5e6", "--eval-batches", "200", "--seed", "42",
         "--tag", "r4_aligned",
         "--out", os.path.join("..", "results", "r4_aligned.jsonl")],
        R4_CKPT,
        os.path.join(LOGD, "r4_aligned.log"),
        os.path.join(LOGD, "r4_aligned.err"),
        "最终 val", 9908)

    if not ok:
        log("r=4 未能完成，不启动 r=1")
        return

    # ---- r=1 ----
    log("r=4 完成，开始 r=1")
    supervise(
        "r1_aligned",
        ["--r", "1", "--mlp-bias", "--batch", "16", "--accum", "16",
         "--epochs", "2", "--lr", "5e-4", "--clip", "1.0",
         "--eval-tokens", "5e6", "--eval-batches", "200", "--seed", "42",
         "--tag", "r1_aligned",
         "--out", os.path.join("..", "results", "r1_aligned.jsonl")],
        R1_CKPT,
        os.path.join(LOGD, "r1_aligned.log"),
        os.path.join(LOGD, "r1_aligned.err"),
        "最终 val", 9908)
    log("全部结束")


if __name__ == "__main__":
    main()
