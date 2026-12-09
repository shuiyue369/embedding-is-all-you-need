# -*- coding: utf-8 -*-
"""r=2 长训监控：每 10 分钟记录一次进度，训练结束（检测完成标记或进程退出）时
输出最终对照并退出。用法： python 10.16/spec/monitor_r2.py
"""
import json
import os
import subprocess
import time

ROOT = r"C:\Users\34318\Desktop\embedding is all you need"
KEY = os.path.join(os.environ["TEMP"], "dsh_ssh", "srv.pem")
HOST = "root@101.96.226.200"
SSH = ["ssh", "-i", KEY, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
       "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL",
       "-o", "ConnectTimeout=25", HOST]
SCP = ["scp", "-i", KEY, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
       "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL",
       "-o", "ConnectTimeout=25"]
LOCAL = os.path.join(ROOT, "10.16", "spec", "results", "server", "r2_long.jsonl")
R1 = os.path.join(ROOT, "10.16", "spec", "results", "server", "r1_long.jsonl")
LOG = os.path.join(ROOT, "10.16", "spec", "logs", "monitor_r2.txt")


def run(cmd, timeout=90):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return "TIMEOUT"


def sshq(cmd):
    return run(SSH + [cmd]).strip()


def load(p):
    if not os.path.exists(p):
        return {}
    return {z["tokens"]: z for z in
            (json.loads(l) for l in open(p, encoding="utf-8") if l.strip())}


def note(msg):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    note("=" * 60)
    note("监控启动")
    deadline = time.time() + 12 * 3600
    while time.time() < deadline:
        # 调用服务器上的探针脚本，避免内联命令的引号被吃掉
        out = sshq("bash /root/exp/probe_r2.sh")
        if "PROBE_OK" not in out:
            note("探测失败（SSH 无响应），60 秒后重试；不判定为训练结束")
            time.sleep(60)
            continue

        n = "?"
        for ln in out.splitlines():
            if ln.startswith("POINTS "):
                n = ln.split(None, 1)[1].strip()
        done = "MARK_YES" in out
        running = "PROC_RUN" in out

        run(SCP + [f"{HOST}:/root/exp/results/long_r2.jsonl", LOCAL])
        r1, r2 = load(R1), load(LOCAL)
        rows = [(t, r1[t], r2[t]) for t in sorted(r2) if t in r1]
        msg = f"点 {n}  进程 {'在跑' if running else '已停'}  完成标记 {'有' if done else '无'}"
        if rows:
            t, a, b = rows[-1]
            ds = [y["val_loss"] - x["val_loss"] for _, x, y in rows]
            d5 = [(y["top5"] - x["top5"]) * 100 for _, x, y in rows]
            win = sum(1 for d in ds if d < 0)
            msg += (f" | {t/1e6:.0f}M r1 {a['val_loss']:.4f} r2 {b['val_loss']:.4f}"
                    f" dVal {b['val_loss']-a['val_loss']:+.4f}"
                    f" | 平均 {sum(ds)/len(ds):+.4f} 近5 {sum(ds[-5:])/len(ds[-5:]):+.4f}"
                    f" | dTop5近5 {sum(d5[-5:])/len(d5[-5:]):+.2f}pp"
                    f" | r2领先 {win}/{len(rows)}")
        note(msg)

        if done or (not running):
            note("训练已结束，输出最终汇总")
            if rows:
                b1 = min(r1.values(), key=lambda z: z["val_loss"])
                b2 = min(r2.values(), key=lambda z: z["val_loss"])
                note(f"r=1 长训最优: val {b1['val_loss']:.4f} ppl {b1['ppl']:.2f} "
                     f"top5 {b1['top5']*100:.2f}% @ {b1['tokens']/1e6:.1f}M")
                note(f"r=2 长训最优: val {b2['val_loss']:.4f} ppl {b2['ppl']:.2f} "
                     f"top5 {b2['top5']*100:.2f}% @ {b2['tokens']/1e6:.1f}M")
                note(f"差值: dVal {b2['val_loss']-b1['val_loss']:+.4f}  "
                     f"dTop5 {(b2['top5']-b1['top5'])*100:+.2f}pp")
            note("监控退出")
            return
        time.sleep(600)
    note("超过 12 小时仍未结束，监控退出")


if __name__ == "__main__":
    main()
