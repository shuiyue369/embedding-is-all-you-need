#!/bin/bash
export PIP_ROOT_USER_ACTION=ignore
PIP="env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy python3 -m pip"
$PIP install -q --disable-pip-version-check -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com typing_extensions sympy networkx filelock fsspec jinja2 numpy 2>&1 | tail -3
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" 2>&1 | tail -3
