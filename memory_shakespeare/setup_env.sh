#!/bin/bash
export PIP_ROOT_USER_ACTION=ignore
curl --noproxy '*' -sL -o /tmp/get-pip.py https://mirrors.aliyun.com/pypi/get-pip.py
python3 /tmp/get-pip.py --no-warn-script-location 2>&1 | tail -2
python3 -m pip install -q --disable-pip-version-check -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com torch numpy pyarrow 2>&1 | tail -5
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
