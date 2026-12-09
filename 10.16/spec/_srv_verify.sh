#!/bin/bash
echo "=== pip 状态 ==="
pgrep -f 'pip3' >/dev/null && echo BUSY || echo IDLE
echo
echo "=== torch / CUDA ==="
python3 - <<'PY'
try:
    import torch
    print("torch", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
        p = torch.cuda.get_device_properties(0)
        print("capability:", p.major, p.minor, " memory:", round(p.total_memory/1e9,1), "GB")
        # bf16 支持性测试（T4 是 SM7.5，原生不支持 bf16 张量核）
        for dt, name in ((torch.bfloat16,"bf16"), (torch.float16,"fp16"), (torch.float32,"fp32")):
            try:
                a = torch.randn(512,512, device='cuda', dtype=dt)
                b = torch.randn(512,512, device='cuda', dtype=dt)
                c = a @ b
                torch.cuda.synchronize()
                print(f"  {name} matmul: OK")
            except Exception as e:
                print(f"  {name} matmul: FAIL {type(e).__name__}: {str(e)[:80]}")
        # autocast bf16 前向测试
        import torch.nn as nn
        m = nn.Linear(256,256).cuda()
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = m(torch.randn(8,128,256, device='cuda'))
            print("  autocast bf16 forward: OK, out dtype =", y.dtype)
        except Exception as e:
            print("  autocast bf16 forward: FAIL", type(e).__name__, str(e)[:80])
except Exception as e:
    print("torch 不可用:", type(e).__name__, str(e)[:120])
PY
