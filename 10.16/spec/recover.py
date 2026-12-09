# -*- coding: utf-8 -*-
"""服务器恢复编排器：探测 -> 上传缺失文件 -> 执行 bootstrap -> 确认 r=2 长训在跑。

可在服务器恢复后反复执行，幂等。
用法： python 10.16/spec/recover.py
"""
import os
import subprocess
import sys
import time

ROOT = r"C:\Users\34318\Desktop\embedding is all you need"
KEY = os.path.join(os.environ["TEMP"], "dsh_ssh", "srv.pem")
HOST = "root@101.96.226.200"
SSH = ["ssh", "-i", KEY, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
       "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL",
       "-o", "ConnectTimeout=20", HOST]
SCP = ["scp", "-i", KEY, "-o", "IdentitiesOnly=yes", "-o", "BatchMode=yes",
       "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=NUL",
       "-o", "ConnectTimeout=20"]

BOOTSTRAP = os.path.join(ROOT, "10.16", "spec", "_srv_bootstrap.sh")
CORPUS_GZ = os.path.join(ROOT, "10.16", "spec", "data", "thuc_clean.jsonl.gz")
CODE_TAR = os.path.join(os.environ["TEMP"], "spec_code.tar.gz")


def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "timeout"


def probe():
    code, out = run(SSH + ["echo ALIVE"], timeout=40)
    return code == 0 and "ALIVE" in out


def main():
    print("探测服务器 ...")
    if not probe():
        print("  服务器不可达，退出（稍后重试）")
        return 1
    print("  服务器在线")

    # 上传 bootstrap
    code, out = run(SCP + [BOOTSTRAP, f"{HOST}:/root/bootstrap.sh"], timeout=120)
    print(f"  上传 bootstrap: {'OK' if code == 0 else 'FAIL ' + out[:100]}")

    # 检查是否需要代码/语料
    code, out = run(SSH + ["test -f /root/exp/models/rowmodel_spec.py && echo HAS_CODE || echo NO_CODE"])
    need_code = "NO_CODE" in out
    code, out2 = run(SSH + ["ls /root/exp/data/THUCNews/*.jsonl 2>/dev/null | wc -l"])
    need_corpus = out2.strip() in ("0", "")

    if need_code:
        if not os.path.exists(CODE_TAR):
            print("  重新打包代码 ...")
            subprocess.run(["tar", "-czf", CODE_TAR, "-C",
                            os.path.join(ROOT, "10.16", "spec"),
                            "models", "train", "tests"], check=False)
        code, out = run(SCP + [CODE_TAR, f"{HOST}:/root/exp/code.tar.gz"], timeout=300)
        print(f"  上传代码: {'OK' if code == 0 else 'FAIL ' + out[:100]}")

    if need_corpus:
        if not os.path.exists(CORPUS_GZ):
            print(f"  !! 缺少本地语料压缩包 {CORPUS_GZ}")
        else:
            print("  上传语料（121MB，约 5-10 分钟）...")
            code, out = run(SCP + [CORPUS_GZ, f"{HOST}:/root/exp/data/corpus.jsonl.gz"],
                            timeout=3600)
            print(f"  上传语料: {'OK' if code == 0 else 'FAIL ' + out[:100]}")

    # 执行 bootstrap（装 torch/驱动、解压、启动训练）
    code, out = run(SSH + ["bash /root/bootstrap.sh"], timeout=7200)
    print("---- bootstrap 输出 ----")
    print(out[-3000:])
    return 0 if code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
