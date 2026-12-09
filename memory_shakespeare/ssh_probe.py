# -*- coding: utf-8 -*-
"""Probe the rented GPU server over SSH."""
import paramiko

HOST = "cpod-1xs0yhv86hiw-s3.podtcp.compshare.cn"
PORT = 22291
USER = "root"
PASS = "0V2ubC6784Od3m5S"

COMMANDS = [
    "hostname; uname -a",
    "nvidia-smi",
    "nproc; free -g | head -3; df -h / | tail -1",
    "python3 -V; which python3",
    "python3 -c 'import torch; print(torch.__version__)' 2>&1 | tail -1",
    "python3 -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count())' 2>&1 | tail -1",
    "pip3 --version 2>&1 | head -1",
    "ls -la /root | head -15",
]

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
client.connect(HOST, port=PORT, username=USER, password=PASS, timeout=30,
               allow_agent=False, look_for_keys=False)
for cmd in COMMANDS:
    stdin, stdout, stderr = client.exec_command(cmd, timeout=60)
    out = stdout.read().decode("utf-8", "replace").strip()
    err = stderr.read().decode("utf-8", "replace").strip()
    print("$ " + cmd)
    print(out if out else "(no stdout)")
    if err:
        print("[stderr] " + err[:400])
    print("-" * 60)
client.close()
