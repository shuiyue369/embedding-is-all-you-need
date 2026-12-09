# -*- coding: utf-8 -*-
"""无人值守顺序训练执行器（Python 版，参数用列表传递，避免引号问题）。

顺序: c2 -> c3 -> c1，每个训到过拟合（patience=3）或跑满 3B token。
OOM 时把 batch 减半、accum 翻倍（保持等效批次 128），带 --resume 重试。
"""
import os
import subprocess
import sys
import time

ROOT = r"C:\Users\34318\Desktop\embedding is all you need"
PY = os.path.join(os.path.dirname(ROOT),
                  r"V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe")
TRAIN = os.path.join(ROOT, "10.16", "spec", "train", "train_spec.py")
RES = os.path.join(ROOT, "10.16", "spec", "results")
LOGS = os.path.join(ROOT, "10.16", "spec", "logs")
STATUS = os.path.join(LOGS, "run_all_status.txt")
TOKENS = 3_000_000_000
# patience 从 3 改为 10：实测 val 标准误约 0.0055，而相邻点差异常在 0.005~0.015，
# patience=3（= 98M token 无改善）会在 24% 进度处因噪声误停，远早于真正的过拟合。
# 10 次 = 328M token 无改善才停，约 1.1 小时，足以区分噪声与真平台。
PATIENCE = 10

CFGS = [
    {"name": "c2_r1_d512_b2", "r": 1, "d": 512, "b": 2},
    {"name": "c3_r2_d512_b2", "r": 2, "d": 512, "b": 2},
    {"name": "c1_r4_d256_b5", "r": 4, "d": 256, "b": 5},
]


def note(msg):
    line = "[{}] {}".format(time.strftime("%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    os.makedirs(LOGS, exist_ok=True)
    with open(STATUS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def tail(path, n=60):
    """读日志尾部。注意：子进程输出是本地代码页(GBK)，必须容错解码，
    否则解码异常会让"最佳 val_loss"检测失效，把正常早停误判为崩溃。"""
    if not os.path.exists(path):
        return ""
    for enc in ("utf-8", "gbk", "latin-1"):
        try:
            with open(path, "r", encoding=enc, errors="ignore") as f:
                return "".join(f.readlines()[-n:])
        except Exception:
            continue
    return ""


def run_cfg(c):
    out = os.path.join(RES, "long_{}.jsonl".format(c["name"]))
    log = os.path.join(LOGS, "{}.log".format(c["name"]))
    ckpt = os.path.join(RES, "ckpt_{}.pt".format(c["name"]))
    done = os.path.join(RES, "DONE_{}.txt".format(c["name"]))
    if os.path.exists(done):
        note("{} 已完成，跳过".format(c["name"]))
        return True

    batch, accum = 16, 8
    for attempt in range(1, 4):
        note("启动 {} 第 {} 次 (batch={} accum={} 等效{})".format(
            c["name"], attempt, batch, accum, batch * accum))
        args = [PY, TRAIN, "--corpus", "thuc", "--r", str(c["r"]),
                "--d", str(c["d"]), "--blocks", str(c["b"]),
                "--batch", str(batch), "--accum", str(accum),
                "--tokens", str(TOKENS), "--eval-every", "2000",
                "--eval-nb", "32", "--patience", str(PATIENCE),
                "--out", out, "--ckpt", ckpt, "--resume"]
        t0 = time.time()
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"   # 让子进程输出 UTF-8，避免混合编码
        env["PYTHONUNBUFFERED"] = "1"
        with open(log, "a", encoding="utf-8") as f:
            f.write("\n===== attempt {} {} =====\n".format(
                attempt, time.strftime("%m-%d %H:%M:%S")))
            f.write("CMD: {}\n".format(" ".join(args)))
            f.flush()
            p = subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, env=env)
        dur = (time.time() - t0) / 3600
        txt = tail(log, 120)

        if "最佳 val_loss" in txt:
            note("{} 正常结束，耗时 {:.1f} 小时".format(c["name"], dur))
            with open(done, "w", encoding="utf-8") as f:
                f.write("ok\n")
            return True
        if ("OutOfMemory" in txt) or ("out of memory" in txt):
            note("{} 遇到 OOM，降批重试".format(c["name"]))
            batch = max(4, batch // 2)
            accum *= 2
            continue
        note("{} 异常退出 code={}，30 秒后重试".format(c["name"], p.returncode))
        time.sleep(30)
    note("{} 三次尝试均失败，跳过".format(c["name"]))
    return False


def main():
    note("===== 执行器启动，共 {} 个配置，每个预算 {:.0f}B token =====".format(
        len(CFGS), TOKENS / 1e9))
    for c in CFGS:
        run_cfg(c)
    note("===== 全部配置处理完毕 =====")


if __name__ == "__main__":
    main()
