import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dispatcher
dispatcher.NPROC = 2
from dispatcher import run_batch, task

run_batch([task("W", "fourier_leaky_relu", 9.5e-3, 1337, 3000, 300),
           task("W", "fourier_leaky_relu", 9.5e-3, 1338, 3000, 300)],
          "W: warmup 300 on recommended config")
