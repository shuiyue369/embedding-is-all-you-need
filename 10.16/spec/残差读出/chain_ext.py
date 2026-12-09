# -*- coding: utf-8 -*-
"""扩展语料的自动接力续训：每跑完一个预算段就重置计数器、扩大预算、接着训。

终止条件（任一）：
  · 某段出现「早停」=> 判定过拟合，停止
  · 达到 MAX_TOKENS 上限
  · 段数达到 MAX_PHASES

每段开始时把 ckpt 的 best/bad 重置为 inf/0：
因为续训会让 cosine 调度重新展开，LR 会跳回高位，val 必然先变差一段，
若沿用旧 best，patience 会在"恢复期"误触发早停。
"""
import json
import os
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PY = r"C:\Users\34318\Desktop\V4flash工作区\M3FD-pipeline\.venv-tardal\Scripts\python.exe"
SCRIPT = os.path.join(HERE, "resread.py")
LOGS = os.path.join(HERE, "logs")
CKPT = os.path.join(HERE, "ckpt", "r4_res_ext.pt")
OUT = os.path.join(HERE, "results", "r4_res_ext.jsonl")
STATUS = os.path.join(LOGS, "chain_status.txt")
# phase1 的日志是手动用 Start-Process 启动的，落在 10.16/spec/logs/ 而不是本目录的 logs/
PHASE1_LOG = os.path.join(os.path.dirname(HERE), "logs", "r4_res_ext.log")

STEP_TOK = 1e9             # 每段增加 10 亿 token 预算
MAX_TOKENS = 6e9           # 总预算上限
MAX_PHASES = 6             # 最多续 6 段
PATIENCE = 15


def note(msg):
    line = "[{}] {}".format(time.strftime("%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(STATUS, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def tail_text(path, n=200):
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return "".join(f.readlines()[-n:])


def wait_finish(path, poll=60):
    """等到日志里出现「最佳 val_loss」（训练正常收尾）"""
    while True:
        if "最佳 val_loss" in tail_text(path):
            return True
        time.sleep(poll)


def patch_ckpt():
    if not os.path.exists(CKPT):
        return False
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    ck["best"] = float("inf")
    ck["bad"] = 0
    torch.save(ck, CKPT)
    return ck.get("step")


def run_phase(k, tokens, log):
    note("phase {} 启动：预算 {:.0f}M token，patience {}".format(
        k, tokens / 1e6, PATIENCE))
    args = [PY, SCRIPT, "--r", "4", "--d", "512", "--blocks", "2",
            "--readout", "res", "--data", "ext",
            "--batch", "16", "--accum", "8",
            "--tokens", str(int(tokens)), "--eval-every", "1000",
            "--eval-nb", "32", "--patience", str(PATIENCE),
            "--tag", "r4_res_ext",
            "--out", OUT, "--ckpt", CKPT, "--resume"]
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with open(log, "a", encoding="utf-8") as f:
        f.write("\n===== phase {} {} =====\n".format(
            k, time.strftime("%m-%d %H:%M:%S")))
        f.flush()
        subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, env=env)
    txt = tail_text(log, 400)
    overfit = "早停" in txt
    best = None
    for line in txt.splitlines():
        if line.startswith("最佳 val_loss"):
            best = line.strip()
    note("phase {} 结束  overfit={}  {}".format(k, overfit, best or ""))
    return overfit


def main():
    note("===== 接力续训启动 =====")
    # 等第一段（当前正在跑的那个 1B）结束
    note("等待 phase1（当前 1B 预算）结束…")
    wait_finish(PHASE1_LOG)
    note("phase1 完成")

    tokens = 1e9
    for k in range(2, 2 + MAX_PHASES):
        tokens += STEP_TOK
        if tokens > MAX_TOKENS:
            note("达到总预算上限 {:.0f}M，停止".format(MAX_TOKENS / 1e6))
            break
        step = patch_ckpt()
        if step is None:
            note("检查点不存在，停止")
            break
        note("已重置 best/bad（ckpt step={}）".format(step))
        log = os.path.join(LOGS, "r4_res_ext_ph{}.log".format(k))
        overfit = run_phase(k, tokens, log)
        if overfit:
            note("!!! 判定过拟合，接力结束 !!!")
            break
    else:
        note("达到最大段数，接力结束")
    note("===== 接力续训退出 =====")


if __name__ == "__main__":
    main()
