#!/bin/bash
set -e
cd /root
if [ -f torch.whl ]; then
  mv -f torch.whl 'torch-2.4.1+cu121-cp310-cp310-linux_x86_64.whl'
fi
ls -l /root/*.whl
echo "=== 安装 torch ==="
pip3 install --no-cache-dir '/root/torch-2.4.1+cu121-cp310-cp310-linux_x86_64.whl' 2>&1 | tail -6
echo "=== 安装 numpy ==="
pip3 install --no-cache-dir -i https://mirrors.aliyun.com/pypi/simple/ numpy 2>&1 | tail -3
echo "=== 验证 ==="
python3 - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("gpu:", p.name, "capability", p.major, p.minor, round(p.total_memory/1e9,1), "GB")
    for dt, name in ((torch.bfloat16,"bf16"), (torch.float16,"fp16"), (torch.float32,"fp32")):
        try:
            a = torch.randn(512,512, device='cuda', dtype=dt); b = torch.randn(512,512, device='cuda', dtype=dt)
            _ = a @ b; torch.cuda.synchronize()
            print(f"  {name} matmul OK")
        except Exception as e:
            print(f"  {name} matmul FAIL {type(e).__name__} {str(e)[:70]}")
    import torch.nn as nn
    m = nn.Linear(256,256).cuda()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = m(torch.randn(8,128,256, device='cuda'))
        print("  autocast bf16 forward OK, out dtype =", y.dtype)
    except Exception as e:
        print("  autocast bf16 forward FAIL", type(e).__name__, str(e)[:70])
PY
