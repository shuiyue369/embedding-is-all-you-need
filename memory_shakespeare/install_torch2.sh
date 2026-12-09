#!/bin/bash
ps -eo pid,cmd | grep '[p]ip install' | awk '{print $1}' | xargs -r kill -9
mkdir -p /root/wheels
cd /root/wheels
URL=https://mirrors.aliyun.com/pypi/packages/54/91/365b45c4c8a16c7c398354b341273d15cdbd01c9feeadac16a02ce070b27/torch-2.14.1-cp310-cp310-manylinux_2_28_x86_64.whl
echo "downloading torch wheel with curl ..."
curl --noproxy '*' -L --max-time 600 -o torch.whl "$URL" -w 'curl: code=%{http_code} size=%{size_download} speed=%{speed_download}\n'
ls -lh torch.whl
echo "installing torch (no deps) ..."
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy python3 -m pip install --no-deps --disable-pip-version-check /root/wheels/torch.whl 2>&1 | tail -3
echo "installing numpy + pyarrow ..."
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy python3 -m pip install --disable-pip-version-check -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com numpy pyarrow 2>&1 | tail -2
echo "import test:"
python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"
