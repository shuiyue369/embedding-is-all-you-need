#!/bin/bash
echo "apt procs: $(ps aux | grep -c '[a]pt-get')"
for u in https://mirrors.aliyun.com/pypi/get-pip.py https://bootstrap.pypa.io/get-pip.py; do
  echo -n "$u -> "
  curl --noproxy '*' -s -o /dev/null -w 'code=%{http_code} size=%{size_download} speed=%{speed_download}\n' --max-time 25 "$u"
done
echo -n "tuna index -> "
curl --noproxy '*' -s -o /dev/null -w 'code=%{http_code} size=%{size_download} speed=%{speed_download}\n' --max-time 20 https://pypi.tuna.tsinghua.edu.cn/simple/pip/
