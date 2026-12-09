import torch, time
import model50 as M
T = 1024
for ck in (True, False):
    cfg = M.Config50(); torch.manual_seed(0)
    model = M.MemoryGPT50(cfg).cuda(); opt = M.make_optimizer(model)
    idx = torch.randint(0,50257,(1,T),device='cuda'); tgt = torch.randint(0,50257,(1,T),device='cuda')
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        for i in range(2):
            if i == 1: t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = model(idx, chunk_size=256, use_checkpoint=ck)
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1,50257), tgt.reshape(-1))
            loss.backward(); opt.step()
        torch.cuda.synchronize(); dt = time.time() - t0
        print('outer_ckpt=%-5s | %6.2f s/step | %6.0f tok/s | peak %5.0f MB | loss %.4f'
              % (ck, dt, T/dt, torch.cuda.max_memory_allocated()/2**20, loss.item()))
    except torch.cuda.OutOfMemoryError:
        print('outer_ckpt=%s OOM' % ck)
    del model; torch.cuda.empty_cache()
