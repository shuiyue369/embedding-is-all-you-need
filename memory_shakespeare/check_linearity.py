import torch, torch.nn.functional as F

torch.manual_seed(0)
n, m, stride = 6, 20, 2
s = (m - n) // stride + 1
M1 = torch.randn(1, 1, m, m, dtype=torch.float64)
p = F.unfold(M1, kernel_size=n, stride=stride).reshape(n * n, s * s)
A1 = torch.randn(n * n, dtype=torch.float64)
A2 = torch.randn(n * n, dtype=torch.float64)
w1, w2 = 0.3, 0.7

F1 = (A1 @ p).reshape(s, s)
F2 = (A2 @ p).reshape(s, s)
mix_then_conv = ((w1 * A1 + w2 * A2) @ p).reshape(s, s)
conv_then_mix = w1 * F1 + w2 * F2
print('conv-then-mix vs mix-then-conv (pre-GELU): max diff %.3e'
      % (mix_then_conv - conv_then_mix).abs().max().item())

g_then_mix = w1 * F.gelu(F1) + w2 * F.gelu(F2)
mix_then_g = F.gelu(mix_then_conv)
print('GELU-then-mix vs mix-then-GELU: max diff %.3e'
      % (g_then_mix - mix_then_g).abs().max().item())
