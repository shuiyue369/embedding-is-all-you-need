"""收尾批次：在推荐配置（leaky_relu @ 9.5e-3）上补 warmup 与第 6 个种子。"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dispatcher import run_batch, task  # noqa: E402

if __name__ == "__main__":
    tasks = [
        task("I", "fourier_leaky_relu", 9.5e-3, 1337, 3000, 50),
        task("I", "fourier_leaky_relu", 9.5e-3, 1337, 3000, 300),
        task("I", "fourier_leaky_relu", 9.5e-3, 1342, 3000, 100),
    ]
    run_batch(tasks, "I: warmup + 6th seed on the recommended config")
