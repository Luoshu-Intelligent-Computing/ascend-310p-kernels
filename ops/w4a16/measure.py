"""Production p50 and independent whole-kernel controls, never prefix attribution."""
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
    resident = lambda: ops.profile(*args, 1)
    transfers = lambda: ops.profile(*args, 2)
    fns = [native, resident, transfers]
    out = native().cpu()
    assert torch.equal(out[:, :128].view(torch.uint8), resident().cpu()[:, :128].view(torch.uint8))
    assert torch.count_nonzero(transfers().cpu()) == 0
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
    # Separate non-interleaved cohorts, with no control launches in the queue.
    check = []
    for fn in fns:
        series = []
        for _ in range(TIMED):
            start.record()
            out = fn()
            stop.record()
            stop.synchronize()
            series.append(start.elapsed_time(stop))
            del out
        check.append(series)
    second_wall = [timed(native, sync)[1] for _ in range(TIMED)]
    med = list(map(median, samples))
    print(json.dumps(dict(k=k, n=n, event=med[0], wall=median(wall),
                          GB_s=p.numel()/med[0]/1e6, native_resident_io_ms=med,
                          check_ms=list(map(median, check)), check_wall=median(second_wall),
                          samples=samples, check=check, wall_samples=wall, second_wall=second_wall)),
          flush=True)


if __name__ == '__main__':
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.ops.load_library(sys.argv[1])
    for shape in SHAPES:
        measure(*shape)
