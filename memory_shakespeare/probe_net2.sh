#!/bin/bash
test_url () {
  echo -n "$1 -> "
  curl --noproxy '*' -s -o /dev/null -w 'code=%{http_code} size=%{size_download} speed=%{speed_download}\n' --max-time 15 "$1"
}
test_url "https://hf-mirror.com/datasets/JeanKaddour/minipile/resolve/main/data/validation-00000-of-00001-a2192e61a091cecb.parquet"
test_url "https://ai.atomgit.com/hf_mirrors/JeanKaddour/minipile/resolve/main/data/validation-00000-of-00001-a2192e61a091cecb.parquet"
test_url "https://modelscope.cn/api/v1/datasets"
test_url "https://mirrors.aliyun.com/pypi/simple/"
echo "--- proxies ---"
env | grep -i _proxy | head -5
