#!/bin/bash
ps -eo pid,cmd | grep '[p]ip install' | awk '{print $1}' | xargs -r kill -9
export PIP_ROOT_USER_ACTION=ignore
PY=/usr/local/miniconda3/envs/py312/bin/python
$PY -m pip install -q --disable-pip-version-check -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com pyarrow 2>&1 | tail -2
$PY -c "import torch, pyarrow, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('pyarrow', pyarrow.__version__, 'numpy', numpy.__version__)"
