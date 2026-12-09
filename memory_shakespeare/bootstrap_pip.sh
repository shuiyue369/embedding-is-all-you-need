#!/bin/bash
pkill -9 -f apt-get 2>/dev/null
sleep 1
cd /tmp
html=$(curl -s --max-time 30 https://pypi.tuna.tsinghua.edu.cn/simple/pip/)
url=$(echo "$html" | grep -o 'https://[^"#]*\.whl' | tail -1)
echo "wheel: $url"
curl -sL --max-time 180 -o /tmp/pip.whl "$url"
ls -l /tmp/pip.whl
python3 /tmp/pip.whl/pip install --no-index --disable-pip-version-check /tmp/pip.whl 2>&1 | tail -3
python3 -m pip -V
