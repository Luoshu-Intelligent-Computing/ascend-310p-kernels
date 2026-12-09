"""K2b stream-event prefix attribution; only prefix 5 produces GEMV results."""
import json
from statistics import median
import sys

import torch
import torch_npu

from test_layers import fixture, oracle, SHAPES
from k1_baseline import timed, TIMED, WARMUP


def measure(k, n):
    x, p, s, _ = fixture(k, n, 31001, 'random')
    args = [v.to('npu:0') for v in (x, p, s)]
    ops = torch.ops.k2_w4
    native = lambda: ops.gemv(*args)
    fns = [lambda i=i: ops.profile(*args, i) for i in range(7)] + [native]
    out = native().cpu()
    assert torch.equal(out.view(torch.uint8), fns[5]().cpu().view(torch.uint8))
    torch.testing.assert_close(out, oracle('gemv', x, p, s).half(), rtol=1e-3, atol=2e-4)
    start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
    samples = [[] for _ in fns]
    sync = torch.npu.synchronize
    for fn in fns:
        for _ in range(WARMUP):
            fn()
    sync()
    for j in range(TIMED):
        for offset in range(len(fns)):
            i = (j + offset) % len(fns)
            start.record()
            out = fns[i]()
            stop.record()
            stop.synchronize()
            samples[i].append(start.elapsed_time(stop))
            del out
    wall = [timed(native, sync)[1] for _ in range(TIMED)]
    med = list(map(median, samples))
    parts = [med[i+1] - med[i] for i in range(5)]
    print(json.dumps(dict(k=k, n=n, event=med[7], wall=median(wall),
                          GB_s=p.numel()/med[7]/1e6, prefix=med[:7], parts=parts,
                          pct=[100*v/med[7] for v in parts], samples=samples, wall_samples=wall)),
          flush=True)


if __name__ == '__main__':
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.ops.load_library(sys.argv[1])
    for shape in SHAPES:
        measure(*shape)
