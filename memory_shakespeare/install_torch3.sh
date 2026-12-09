#!/bin/bash
cd /root/wheels
mv -f torch.whl torch-2.14.1-cp310-cp310-manylinux_2_28_x86_64.whl
env -u HTTP_PROXY -u HTTPS_PROXY -u http_proxy -u https_proxy python3 -m pip install --no-deps --disable-pip-version-check ./torch-2.14.1-cp310-cp310-manylinux_2_28_x86_64.whl 2>&1 | tail -3
python3 -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available())" 2>&1 | tail -3
python3 -m pip list 2>/dev/null | grep -Ei 'numpy|pyarrow'
