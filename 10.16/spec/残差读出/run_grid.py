# -*- coding: utf-8 -*-
"""残差读出网格：同一架构下对比 mean / res 两种读出。

对照设计（同 r 下只差读出方式）：
    mean: logits = (1/r) Σ_i lg_i
    res : logits = (1/r) Σ_i lg_i + Σ_i t_i (lg_{i+1} − lg_i),  t 初值 0
    两者参数量只差 r−1 个标量。

顺序按"信息量/耗时"排：先 r=2（便宜、验证管线），再 r=4（决定性），最后 r=3。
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

# (名字, r, readout)
CFGS = [
    ("r2_mean", 2, "mean"),
    ("r2_res", 2, "res"),
    ("r4_mean", 4, "mean"),
    ("r4_res", 4, "res"),
    ("r3_mean", 3, "mean"),
    ("r3_res", 3, "res"),
]


def note(msg):
    line = "[{}] {}".format(time.strftime("%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(STATUS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def tail(path, n=120):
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
                if line.startswith("有效行权重") or line.startswith("gate t"):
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
    note("===== 残差读出网格启动：{} 个配置 × {:.0f}M token =====".format(
        len(CFGS), TOKENS / 1e6))
    for name, r, readout in CFGS:
        run_one(name, r, readout)
    note("===== 全部完成 =====")


if __name__ == "__main__":
    main()
