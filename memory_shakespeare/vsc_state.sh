#!/bin/bash
ls -la /root/.vscode-server/
echo ---
find /root/.vscode-server -maxdepth 3 -type f -newermt '-10 minutes' -size +1M -exec ls -lh {} \; 2>/dev/null | head
echo ---
ps aux | grep -c '[v]scode-server'
