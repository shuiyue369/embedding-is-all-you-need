# -*- coding: utf-8 -*-
"""Run commands on the rented 4090 box over SSH (key auth)."""
import sys

import paramiko

HOST = "cpod-1xs0yhv86hiw-s3.podtcp.compshare.cn"
PORT = 22291
USER = "root"
KEY = r"C:\Users\34318\Desktop\embedding is all you need\rd.pem"


def connect():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username=USER, key_filename=KEY, timeout=30,
              allow_agent=False, look_for_keys=False)
    return c


def run(c, cmd, timeout=600):
    _, out, err = c.exec_command(cmd, timeout=timeout)
    o = out.read().decode("utf-8", "replace")
    e = err.read().decode("utf-8", "replace")
    return o, e


if __name__ == "__main__":
    cmds = sys.argv[1:] or ["echo hi"]
    c = connect()
    for cmd in cmds:
        o, e = run(c, cmd)
        print("$ " + cmd)
        print(o.strip() if o.strip() else "(empty)")
        if e.strip():
            print("[stderr] " + e.strip()[:400])
        print("-" * 60)
    c.close()
