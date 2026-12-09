# -*- coding: utf-8 -*-
"""检查点完整性校验（训练中定期跑，防止长跑结束时才发现 ckpt 坏了）。

只读文件、不写、不动训练进程。CPU 运行。
"""
import os
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CK = os.path.join(HERE, "ckpt", "r4_res_ext.pt")


def main():
    if not os.path.exists(CK):
        print("  ✗ 检查点不存在")
        return
    st = os.stat(CK)
    print("  文件 {:.1f} MB，最后写入 {}（{:.1f} 分钟前）".format(
        st.st_size / 1e6, time.strftime("%H:%M:%S", time.localtime(st.st_mtime)),
        (time.time() - st.st_mtime) / 60))
    try:
        ck = torch.load(CK, map_location="cpu", weights_only=False)
    except Exception as e:
        print("  ✗ 读取失败：{}".format(e))
        return
    keys = sorted(ck.keys())
    sd = ck["model"]
    n = sum(v.numel() for v in sd.values() if hasattr(v, "numel"))
    print("  顶层键: {}".format(keys))
    print("  step={}  best={}  bad={}".format(
        ck.get("step"), ck.get("best"), ck.get("bad")))
    print("  参数量 {:,}  张量数 {}".format(n, len(sd)))
    has_gate = "gate" in sd
    print("  gate 存在: {}".format(has_gate))
    if has_gate:
        print("  gate 值: {}".format([round(float(v), 4) for v in sd["gate"]]))
    # 优化器状态
    for k in ("opt", "opt2"):
        if k in ck:
            o = ck[k]
            print("  {}: {} 组 state, keys={}".format(
                k, len(o.get("state", {})), sorted(o.keys())))
    ok = (ck.get("step") is not None and n > 0 and has_gate)
    print("  => {}".format("✅ 结构完整" if ok else "✗ 结构异常"))


if __name__ == "__main__":
    main()
