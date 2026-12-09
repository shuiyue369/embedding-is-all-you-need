"""Quick environment probe: verifies that a CUDA-enabled PyTorch is usable.

Run with the interpreter that has torch installed, e.g.
    <venv>\\Scripts\\python.exe env_check.py
"""
import sys

import torch


def main() -> None:
    print("python      :", sys.version.split()[0])
    print("executable  :", sys.executable)
    print("torch       :", torch.__version__)
    print("cuda build  :", torch.version.cuda)
    print("cuda avail  :", torch.cuda.is_available())
    if not torch.cuda.is_available():
        return
    p = torch.cuda.get_device_properties(0)
    print("gpu         :", p.name)
    print("capability  :", f"{p.major}.{p.minor}")
    print("memory GB   :", round(p.total_memory / 2**30, 2))
    print("bf16        :", torch.cuda.is_bf16_supported())
    a = torch.randn(128, 128, device="cuda", dtype=torch.float16)
    b = (a @ a).float().abs().sum().item()
    print("fp16 matmul :", b > 0)
    torch.cuda.empty_cache()
    print("free/total  :", [round(x / 2**30, 2) for x in torch.cuda.mem_get_info()])


if __name__ == "__main__":
    main()
