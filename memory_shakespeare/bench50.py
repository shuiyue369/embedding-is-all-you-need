import torch, time
import model50 as M
for T, ch in ((256,64),(1024,128),(1024,256)):
    cfg = M.Config50(); torch.manual_seed(0)
    model = M.MemoryGPT50(cfg).cuda(); opt = M.make_optimizer(model)
    idx = torch.randint(0,50257,(1,T),device='cuda'); tgt = torch.randint(0,50257,(1,T),device='cuda')
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    try:
        for i in range(2):
            if i == 1: t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = model(idx, chunk_size=ch, use_checkpoint=True)
            loss = torch.nn.functional.cross_entropy(logits.float().reshape(-1,50257), tgt.reshape(-1))
            loss.backward(); opt.step()
        torch.cuda.synchronize(); dt = time.time() - t0
        print('T=%-4d chunk=%-3d | %6.2f s/step | %6.0f tok/s | peak %5.0f MB | loss %.4f'
              % (T, ch, dt, T/dt, torch.cuda.max_memory_allocated()/2**20, loss.item()))
    except torch.cuda.OutOfMemoryError:
        print('T=%-4d chunk=%-3d | OOM' % (T, ch))
    del model; torch.cuda.empty_cache()
