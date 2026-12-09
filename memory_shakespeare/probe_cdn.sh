#!/bin/bash
u="https://hf-mirror.com/datasets/JeanKaddour/minipile/resolve/main/data/train-00000-of-00012-6fbcb5acda05b3c0.parquet"
echo -n "hf-mirror -L 16MB -> "
curl -L --noproxy '*' -s -o /dev/null -r 0-16777215 -w 'code=%{http_code} size=%{size_download} speed=%{speed_download}\n' --max-time 40 "$u"
loc=$(curl --noproxy '*' -sI "$u" | grep -i '^location:' | head -1 | sed 's/^[Ll]ocation: *//' | tr -d '\r')
echo "cdn host: $(echo "$loc" | cut -d/ -f3)"
if [ -n "$loc" ]; then
  echo -n "cdn direct 16MB -> "
  curl -L --noproxy '*' -s -o /dev/null -r 0-16777215 -w 'code=%{http_code} size=%{size_download} speed=%{speed_download}\n' --max-time 40 "$loc"
fi
