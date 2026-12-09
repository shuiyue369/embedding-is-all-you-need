#!/bin/bash
ps -eo pid,cmd | grep '[p]ip install' | awk '{print $1}' | xargs -r kill -9
sleep 2
cd /root
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy nohup python3 -m pip install --disable-pip-version-check -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com torch numpy pyarrow > /root/torch3.log 2>&1 < /dev/null &
sleep 1
echo launched
