import model50 as M
for name, cfg in (('Config50', M.Config50()), ('Config50B', M.Config50B())):
    cfg.check()
    m = M.MemoryGPT50(cfg)
    rep = M.param_report(m)
    mem, attn = rep['memory'], rep['attention']
    print('%s: n=%d m=%d s=%d strides=(%d,%d) layers=%d channels=%d'
          % (name, cfg.n, cfg.m, cfg.s, cfg.stride1, cfg.stride2,
             cfg.n_layer, cfg.n_channel))
    print('   ', rep)
    print('    memory/(mem+attn) = %.4f%%' % (100.0 * mem / (mem + attn)))
    print('    MACs/token = %.1f M' % (cfg.n_layer * cfg.n_channel * 2 * cfg.n * cfg.n * cfg.s * cfg.s / 1e6))
