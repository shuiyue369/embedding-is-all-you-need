# -*- coding: utf-8 -*-
"""Tiny SSH/SFTP helper for the rented GPU box.

usage:
  python ssh_lib.py run "shell command"
  python ssh_lib.py put <local> <remote>
  python ssh_lib.py get <remote> <local>
  python ssh_lib.py script <local_bash_file>     # upload and execute with bash
"""
import sys

import paramiko

import os

HOST = os.environ.get("SSH_HOST", "cpod-1xs0yhv86hiw-s3.podtcp.compshare.cn")
PORT = int(os.environ.get("SSH_PORT", "22291"))
USER = os.environ.get("SSH_USER", "root")
KEY = os.environ.get("SSH_KEY", r"C:\Users\34318\Desktop\embedding is all you need\rd.pem")


def client():
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(HOST, port=PORT, username=USER, key_filename=KEY, timeout=30,
              allow_agent=False, look_for_keys=False)
    return c


def run(c, cmd, timeout=3600):
    _, out, err = c.exec_command(cmd, timeout=timeout, get_pty=False)
    o = out.read().decode("utf-8", "replace")
    e = err.read().decode("utf-8", "replace")
    return o, e


def main():
    c = client()
    try:
        if len(sys.argv) < 2:
            print(__doc__)
            return
        op = sys.argv[1]
        if op == "run":
            o, e = run(c, sys.argv[2])
            print(o, end="")
            if e.strip():
                print("[stderr] " + e, file=sys.stderr)
        elif op == "put":
            sftp = c.open_sftp()
            sftp.put(sys.argv[2], sys.argv[3])
            print("uploaded", sys.argv[2], "->", sys.argv[3])
        elif op == "get":
            sftp = c.open_sftp()
            sftp.get(sys.argv[2], sys.argv[3])
            print("downloaded", sys.argv[2], "->", sys.argv[3])
        elif op == "script":
            sftp = c.open_sftp()
            remote = "/tmp/" + sys.argv[2].split("/")[-1].split("\\")[-1]
            sftp.put(sys.argv[2], remote)
            o, e = run(c, "bash " + remote)
            print(o, end="")
            if e.strip():
                print("[stderr] " + e, file=sys.stderr)
    finally:
        c.close()


if __name__ == "__main__":
    main()
