#!/bin/bash
U=https://update.code.visualstudio.com/commit:69047191fc427f2f92828279aae1d90d8eeda7ab/server-linux-x64/stable
echo -n "noproxy: "
curl --noproxy '*' -sL -o /dev/null -r 0-10485759 -w "%{http_code} %{size_download} %{speed_download}\n" --max-time 20 "$U"
echo -n "proxy:   "
curl -sL -o /dev/null -r 0-10485759 -w "%{http_code} %{size_download} %{speed_download}\n" --max-time 20 "$U"
