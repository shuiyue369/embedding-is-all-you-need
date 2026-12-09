#!/bin/bash
cd /root
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy nohup python3 -m pip install --disable-pip-version-check -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com torch > /root/torch5.log 2>&1 < /dev/null &
sleep 2
echo started
