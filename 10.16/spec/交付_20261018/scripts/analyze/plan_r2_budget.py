# -*- coding: utf-8 -*-
"""r=1 长训结束后，据此给 r=2 定预算，并打印要执行的命令。

判定逻辑：
  1. 在 long_r1.jsonl 里找 val_loss 最小的点（可能是过拟合前的最佳点，也可能是最后一个点）。
  2. 检查是否真的过拟合了：最优之后是否还有 >=1 个更差的点（patience 触发的早停会体现为最优点之后还有几点）。
  3. r=2 的预算 = 1.3 × r=1 达到最优时的 token 数，上限 1.2B，下限 300M。
     （r=2 每步开销大，但收敛所需 token 通常与 r=1 同量级；留 30% 余量。）
"""
import json
import os
import subprocess

ROOT = r"C:\Users\34318\Desktop\embedding is all you need"
LOCAL = os.path.join(ROOT, "10.16", "spec", "results", "server", "r1_long.jsonl")
REMOTE = "root@101.96.226.200:/root/exp/results/long_r1.jsonl"
KEY = os.path.join(os.environ["TEMP"], "dsh_ssh", "srv.pem")


def fetch():
    os.makedirs(os.path.dirname(LOCAL), exist_ok=True)
    cmd = ["scp", "-i", KEY, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
           "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL",
           "-o", "ConnectTimeout=15", REMOTE, LOCAL]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0


def main():
    if not fetch():
        print("服务器上还没有 long_r1.jsonl（r=1 长训尚未开始或未产生评估点）")
        return
    rows = [json.loads(l) for l in open(LOCAL, encoding="utf-8") if l.strip()]
    if not rows:
        print("long_r1.jsonl 为空")
        return
    rows.sort(key=lambda z: z["tokens"])
    best = min(rows, key=lambda z: z["val_loss"])
    after = [z for z in rows if z["tokens"] > best["tokens"]]
    overfit = len(after) >= 1 and all(z["val_loss"] > best["val_loss"] for z in after)

    print(f"r=1 长训已有 {len(rows)} 个评估点")
    print(f"  最优点：{best['tokens']/1e6:.1f}M token，val {best['val_loss']:.4f}，"
          f"ppl {best['ppl']:.2f}，top5 {best['top5']*100:.2f}%")
    last = rows[-1]
    print(f"  最后点：{last['tokens']/1e6:.1f}M token，val {last['val_loss']:.4f}，"
          f"top5 {last['top5']*100:.2f}%")
    if overfit:
        print(f"  -> 已过拟合：最优之后还有 {len(after)} 个更差的点")
    else:
        print("  -> 尚未过拟合（最优点就是最后点，或之后仍有更低的）")

    budget = int(min(1.2e9, max(3e8, best["tokens"] * 1.3)))
    print()
    print(f"建议 r=2 预算 = {budget/1e9:.2f}B token"
          f"（= 1.3 × {best['tokens']/1e6:.1f}M，上限 1.2B、下限 300M）")
    print()
    print("要执行的命令（在服务器上）：")
    print(f"""cd /root/exp && timeout 100000 python3 train/train_spec.py \\
  --corpus thuc --r 2 --blocks 5 --tokens {budget} \\
  --vocab 4000 --batch 128 --eval-every 2000 --patience 3 --eval-nb 32 \\
  --out /root/exp/results/long_r2.jsonl > /root/exp/logs/long_r2.log 2>&1""")


if __name__ == "__main__":
    main()
