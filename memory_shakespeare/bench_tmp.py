import time
import torch
import torch.nn.functional as F

dev = "cuda"
torch.manual_seed(0)


def timeit(fn, n=1):
    fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / n

# 1) raw GPU reference: 4096^3 matmul
A = torch.randn(4096, 4096, device=dev)
B = torch.randn(4096, 4096, device=dev)
t = timeit(lambda: A @ B)
print("matmul 4096^3: %.4f s -> %.1f TFLOPS" % (t, 2 * 4096**3 / t / 1e12))
del A, B
torch.cuda.empty_cache()

x8 = torch.randn(64, 1, 8, 8, device=dev)
w = torch.randn(1, 1, 142, 142, device=dev) * 0.01
ap = F.pad(x8, (141, 141, 141, 141))

t = timeit(lambda: F.conv2d(ap, w))
print("pad290 conv, default   : %.4f s" % t)
torch.backends.cudnn.benchmark = True
t = timeit(lambda: F.conv2d(ap, w), 2)
print("pad290 conv, benchmark : %.4f s" % t)
with torch.amp.autocast("cuda", dtype=torch.float16):
    t = timeit(lambda: F.conv2d(ap, w), 2)
    print("pad290 conv, fp16      : %.4f s" % t)
t = timeit(lambda: F.conv2d(x8, w, padding=134), 2)
print("8x8 conv padding=134   : %.4f s  (mathematically identical)" % t)
out = F.conv2d(x8, w, padding=134)
ref = F.conv2d(ap, w)
print("max |diff| vs padded   : %.3e" % (out - ref).abs().max().item())
