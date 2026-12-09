import torch
with torch.amp.autocast('cuda', dtype=torch.bfloat16):
    print('enabled(cuda):', torch.is_autocast_enabled('cuda'))
    print('enabled():', torch.is_autocast_enabled())
    x = torch.randn(4, device='cuda')
    print('matmul dtype:', (x @ x).dtype)
    y = torch.randn(4, device='cuda', dtype=torch.float32)
    print('cast keeps dtype:', y.to(torch.bfloat16).dtype)
