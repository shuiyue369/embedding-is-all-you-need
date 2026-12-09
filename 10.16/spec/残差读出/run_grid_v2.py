# -*- coding: utf-8 -*-
"""残差读出网格 v2：res 优先队列（用户要求先看 r=4 的 res 结果）。

队列：r4_res → r4_mean → r3_res → r3_mean
（r2_mean 已完成，r2_res 由上一个执行器启动、当前仍在跑，故不列入本队列）

统一 d=512, blocks=2, 300M token, eval 每 1000 步, patience=10, eval-nb 32。
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"C:\Users\34318\Desktop\V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe"
SCRIPT = os.path.join(HERE, "resread.py")
RES = os.path.join(HERE, "results")
CKPT = os.path.join(HERE, "ckpt")
LOGS = os.path.join(HERE, "logs")
STATUS = os.path.join(LOGS, "status.txt")

TOKENS = 300_000_000
PATIENCE = 10
EVAL_EVERY = 1000

CFGS = [
    ("r4_res", 4, "res"),     # ← 用户要求优先
    ("r4_mean", 4, "mean"),
    ("r3_res", 3, "res"),
    ("r3_mean", 3, "mean"),
]


def note(msg):
    line = "[{}] {}".format(time.strftime("%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(STATUS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def tail(path, n=150):
    if not os.path.exists(path):
        return ""
    for enc in ("utf-8", "gbk", "latin-1"):
        try:
            with open(path, "r", encoding=enc, errors="ignore") as f:
                return "".join(f.readlines()[-n:])
        except Exception:
            continue
    return ""


def run_one(name, r, readout):
    out = os.path.join(RES, name + ".jsonl")
    log = os.path.join(LOGS, name + ".log")
    ckpt = os.path.join(CKPT, name + ".pt")
    done = os.path.join(HERE, "DONE_" + name + ".txt")
    if os.path.exists(done):
        note("{} 已完成，跳过".format(name))
        return True

    batch, accum = 16, 8
    for attempt in range(1, 4):
        note("启动 {} (r={} readout={}) 第 {} 次 [batch={} accum={}]".format(
            name, r, readout, attempt, batch, accum))
        args = [PY, SCRIPT, "--r", str(r), "--d", "512", "--blocks", "2",
                "--readout", readout, "--batch", str(batch), "--accum", str(accum),
                "--tokens", str(TOKENS), "--eval-every", str(EVAL_EVERY),
                "--eval-nb", "32", "--patience", str(PATIENCE),
                "--tag", name, "--out", out, "--ckpt", ckpt, "--resume"]
        t0 = time.time()
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        with open(log, "a", encoding="utf-8") as f:
            f.write("\n===== attempt {} {} =====\n".format(
                attempt, time.strftime("%m-%d %H:%M:%S")))
            f.write("CMD: {}\n".format(" ".join(args)))
            f.flush()
            p = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, env=env)
        dur = (time.time() - t0) / 3600
        txt = tail(log)
        if "最佳 val_loss" in txt:
            note("{} 正常结束，耗时 {:.1f} 小时".format(name, dur))
            for line in txt.splitlines():
                if line.startswith("有效行权重") or line.startswith("gate t") \
                        or line.startswith("最佳 val_loss"):
                    note("  " + line.strip())
            with open(done, "w", encoding="utf-8") as f:
                f.write("ok\n")
            return True
        if ("OutOfMemory" in txt) or ("out of memory" in txt):
            note("{} OOM，降批重试".format(name))
            batch = max(4, batch // 2)
            accum *= 2
            continue
        note("{} 异常退出 code={}，30 秒后重试".format(name, p.returncode))
        time.sleep(30)
    note("{} 三次均失败，跳过".format(name))
    return False


def main():
    for d in (RES, CKPT, LOGS):
        os.makedirs(d, exist_ok=True)
    note("===== 队列 v2 启动（res 优先）：{} =====".format(
        " → ".join(n for n, _, _ in CFGS)))
    for name, r, readout in CFGS:
        run_one(name, r, readout)
    note("===== 队列 v2 全部完成 =====")


if __name__ == "__main__":
    main()
