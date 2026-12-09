import model50 as M

cfg = M.ConfigWide2()
cfg.check()
m = M.MemoryGPT50(cfg)
rep = M.param_report(m)
emb = rep['embedding']; att = rep['attention']; mem = rep['memory']
ln = rep['layernorm']; gate = rep['gates']
tot = rep['total']
temps = 2 * cfg.n_channel * cfg.n_layer
print('n=%d N=%d m=%d C=%d L=%d s=%d strides=(%d,%d)'
      % (cfg.n, cfg.N, cfg.m, cfg.n_channel, cfg.n_layer, cfg.s, cfg.stride1, cfg.stride2))
print('coverage scan1: (s-1)*st1+n = %d (m=%d)' % ((cfg.s - 1) * cfg.stride1 + cfg.n, cfg.m))
print('coverage scan2: (n-1)*st2+s = %d (m=%d)' % ((cfg.n - 1) * cfg.stride2 + cfg.s, cfg.m))
print('params total %d | emb %d | attn %d | M1+M2 %d | latent %d | LN %d | gates %d | temps %d'
      % (tot, emb, att, rep['M1'] + rep['M2'], rep['latent'], ln, gate, temps - gate))
print('memory/(memory+attention) = %.2f%%' % (100.0 * mem / (mem + att)))
macs = cfg.n_layer * cfg.n_channel * 2 * cfg.n * cfg.n * cfg.s * cfg.s
print('memory MACs/token = %.1f M | response activations/token = %d'
      % (macs / 1e6, cfg.n_layer * cfg.n_channel * cfg.s * cfg.s))
print('temperature inits: temp1=%.1f temp2=%.1f' % (m.blocks[0].memory.temp1[0].item(), m.blocks[0].memory.temp2[0].item()))
