# -*- coding: utf-8 -*-
"""常驻监控：每 10 分钟把一行快照追加到 logs/watch.log。

作用：把「轮询训练」变成「读日志」，避免反复执行同一命令；
      同时留下完整的时间序列记录，事后可查。
运行 12 小时后自动退出（避免僵尸进程）。
"""
import json
import math
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
JSONL = os.path.join(HERE, "results", "r4_res_ext.jsonl")
CKPT = os.path.join(HERE, "ckpt", "r4_res_ext.pt")
LOG = os.path.join(HERE, "logs", "watch.log")

INTERVAL = 600          # 秒
MAX_HOURS = 12


def line():
    if not os.path.exists(JSONL):
        return "no-jsonl"
    rows = [json.loads(l) for l in open(JSONL, encoding="utf-8") if l.strip()]
    rows.sort(key=lambda z: z["step"])
    z = rows[-1]
    ph2 = [r for r in rows if r["step"] > 61035]
    best = min(ph2, key=lambda r: r["val_loss"]) if ph2 else z
    w = z["weights"]
    n = math.sqrt(sum(v * v for v in w))
    age = (time.time() - os.path.getmtime(CKPT)) / 60 if os.path.exists(CKPT) else -1
    return ("step {:>6}  {:.3f}B ({:.1f}%)  val {:.4f}  seg_best {:.4f}  "
            "top5 {:.2f}%  |w| {:.3f}  ckpt_age {:.0f}min".format(
                z["step"], z["tokens"] / 1e9, z["tokens"] / 2e9 * 100,
                z["val_loss"], best["val_loss"], z["top5"] * 100, n, age))


def main():
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    t0 = time.time()
    with open(LOG, "a", encoding="utf-8") as f:
        f.write("\n===== watch 启动 {} =====\n".format(
            time.strftime("%m-%d %H:%M:%S")))
        f.flush()
        while time.time() - t0 < MAX_HOURS * 3600:
            msg = "[{}] {}".format(time.strftime("%H:%M:%S"), line())
            f.write(msg + "\n")
            f.flush()
            time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
