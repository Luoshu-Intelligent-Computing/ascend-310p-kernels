"""K2e device event cohorts; all oracle and witness checks finish before timing."""
import json
from pathlib import Path
from statistics import median
import sys

import torch
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_layers import SHAPES, fixture, oracle


def witnesses(p):
    n, half_k = p.shape
    tiles = p.reshape(-1, 16, half_k)
    pairs = tiles[:, ::8, :8].short()
    digits = torch.stack((pairs % 16, pairs // 16), -1)
    halves = torch.where(digits < 8, digits, digits-16).half().contiguous().view(torch.uint8)
    unpack = halves.reshape(-1, 8, 64).transpose(0, 1).contiguous().flatten()
    raw = tiles[:, 0, :32].reshape(-1, 8, 32).transpose(0, 1)
    copy = torch.cat((raw[:, ::2], raw[:, 1::2]), dim=1).flatten()
    return {'unpack': unpack, 'copy': copy}


def cohort(k, n, sink):
    x, p, s, _ = fixture(k, n, 31001, 'random')
    args = [v.to('npu:0') for v in (x,p,s)]
    full = lambda: torch.ops.k2_w4.gemv(*args)
    torch.testing.assert_close(full().cpu(), oracle('gemv', x, p, s).half(), rtol=1e-3, atol=2e-4)
    fns = {'full': full}
    for kind, expected in witnesses(p).items():
        op = getattr(torch.ops.k2e, kind)
        for label, mode in (('on', sink), ('off', 0)):
            flag = torch.tensor([mode], dtype=torch.int32, device='npu:0')
            out = torch.full_like(expected, 0xa5, device='npu:0')
            fn = lambda op=op, flag=flag, out=out: op(args[1], flag, out)
            want = expected if mode else torch.full_like(expected, 0xa5)
            assert torch.equal(fn().cpu(), want), (kind, mode, k, n)
            fns[f'{kind}_{label}'] = fn
    ev0, ev1 = (torch.npu.Event(enable_timing=True) for _ in range(2))
    keys = list(fns)
    series = {key: [] for key in keys}
    for fn in fns.values():
        for _ in range(10):
            fn()
    torch.npu.synchronize()
    for j in range(200):
        for key in keys[j%5:] + keys[:j%5]:
            ev0.record()
            out = fns[key]()
            ev1.record()
            ev1.synchronize()
            series[key].append(ev0.elapsed_time(ev1))
            del out
    stats = {key: [median(seq), sorted(seq)[189]] for key, seq in series.items()}
    overhead = {key: 1 - stats[f'{key}_off'][0]/stats[f'{key}_on'][0] for key in ('unpack','copy')}
    print('K2e', json.dumps(dict(k=k,n=n,sink=sink,stats=stats,overhead=overhead,samples=series)), flush=True)
    if k==n==2304:
        assert abs(stats['full'][0]/0.20750-1) <= 0.05, 'production p50 did not reproduce'
    return max(overhead.values())


if __name__ == '__main__':
    assert torch.npu.device_count()==1
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.ops.load_library(sys.argv[1])
    if max(cohort(k,n,1) for k,n in SHAPES) > 0.10:
        print('K2e: switching all shapes to one coalesced witness per block', flush=True)
        assert max(cohort(k,n,2) for k,n in SHAPES) <= 0.10, 'coalesced consumption exceeds 10%'
