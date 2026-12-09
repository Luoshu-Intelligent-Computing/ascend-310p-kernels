"""Independent numerical, isolated blockIdx and concurrent PMU workloads."""
import argparse
import json
from statistics import median

import torch
import torch_npu

from test_layers import BOUNDARY, fixture, oracle, SHAPES


def rounding():
    for stage in ('dot', 'gemv'):
        rows = 16 if stage == 'gemv' else 1
        cases = [(2304 if c == 'bytes' else 128, rows, c) for c in BOUNDARY]
        shapes = SHAPES if stage == 'gemv' else ((2304, 1), (3072, 1))
        cases.extend((k,n,'random') for k,n in shapes)
        for k, n, case, seed in ((k,n,c,s) for k,n,c in cases for s in (31001,31002)):
            x, p, s, _ = fixture(k, n, seed, case)
            ref = oracle(stage, x, p, s)
            digits = torch.stack((p & 15, p >> 4), dim=-1).short()
            q = ((digits ^ 8) - 8).double().view(n, -1, 128)
            post = ((q*x.double().view(1, -1, 128)).sum(-1)*s.double()).sum(-1).view(1,n)
            torch.testing.assert_close(post, ref, rtol=0, atol=1e-12)
            y = getattr(torch.ops.k2_w4, stage)(*(v.to('npu:0') for v in (x,p,s))).cpu()
            rounded = ref.half()
            mask = y != rounded
            row = dict(stage=stage, case=case, k=k, n=n, seed=seed, unequal=int(mask.sum()), fp64_gap=float((post-ref).abs().max()))
            if mask.any():
                a, b = y[mask], rounded[mask]
                assert torch.equal(torch.nextafter(b,a), a), 'not adjacent half values'
                dist = ((a.double()+b.double())/2-ref[mask]).abs()
                i = int((y.double()-rounded.double()).abs().argmax())
                row.update(max_midpoint_dist=float(dist.max()), i=i, actual=float(y[0,i]),
                           rounded=float(rounded[0,i]), reference=float(ref[0,i]))
            print('rounding', json.dumps(row), flush=True)


def block_times(args):
    gold = torch.ops.k2_w4.gemv(*args).cpu().view(-1,16)
    start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
    samples = [[] for _ in range(8)]
    for j in range(210):
        for off in range(8):
            i = (j+off)%8
            start.record()
            out = torch.ops.k2_w4.profile(*args, 8+i)
            stop.record()
            stop.synchronize()
            if j >= 10:
                samples[i].append(start.elapsed_time(stop))
            if j == 0:
                assert torch.equal(out.cpu().view(-1,16)[i::8], gold[i::8])
    print('isolated_blockidx_ms', json.dumps(list(map(median, samples))))


def concurrent(args):
    # No other NPU compute in this process. H2D and CPU fixtures precede the stream events.
    start, stop = (torch.npu.Event(enable_timing=True) for _ in range(2))
    fn = torch.ops.k2_w4.gemv
    batches = []
    for _ in range(2):
        start.record()
        for _ in range(2048):
            out = fn(*args)
        stop.record()
        stop.synchronize()
        batches.append(start.elapsed_time(stop)/2048)
    print('concurrent_event_ms', json.dumps(batches), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('library')
    parser.add_argument('mode', choices=['rounding', 'blocks', 'concurrent'])
    opts = parser.parse_args()
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.ops.load_library(opts.library)
    if opts.mode == 'rounding':
        rounding()
    else:
        x, p, s, _ = fixture(2304, 2304, 31001, 'random')
        values = [v.to('npu:0') for v in (x,p,s)]
        (block_times if opts.mode == 'blocks' else concurrent)(values)
