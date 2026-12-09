"""Independent serialized-input CPU oracle and individual 310P layer tests."""
import json
from itertools import product

import torch


SHAPES = tuple(product((2304, 3072), (2304, 3072, 4096)))  # K,N
BOUNDARY = ('zero', 'minus8', 'plus7', 'alternating', 'one', 'bytes', 'precision')


def fixture(k, n, seed, case):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((1, k), generator=gen).half()
    if case == 'random':
        original = (torch.randn((n, k), generator=gen) / 32).half()
        groups = original.float().reshape(n, -1, 128)
        s = (groups.abs().amax(-1) / 7).half()
        q = (groups / s.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8).reshape(n, k)
        p = ((q[:, ::2] & 15) | (q[:, 1::2] << 4)).byte()
        return x, p, s, original
    s = (torch.rand((n, k//128), generator=gen) + 0.125).half()
    p = torch.zeros((n, k//2), dtype=torch.uint8)
    if case == 'minus8':
        p.fill_(0x88)
    elif case == 'plus7':
        p.fill_(0x77)
    elif case == 'alternating':
        p[:, ::2], p[:, 1::2] = 0x88, 0x77
    elif case == 'one':
        p[-1, -1] = 0x80  # only the last, odd K lane is active
    elif case == 'bytes':
        p[:] = torch.arange(k//2).byte()
    elif case == 'precision':
        p[:, 0] = 0xf3
        x.zero_()
        x[0, 0], x[0, 1] = 1, 3
        s.fill_(1 + 2**-10)
    elif case != 'zero':
        raise ValueError(case)
    return x, p, s, None


def oracle(stage, x, packed, scales):
    # Decode both digits as base-16 integers, independently of kernel bit ops.
    v = packed.to(torch.int16)
    digits = torch.stack((v % 16, v // 16), -1).flatten(1)
    q = torch.where(digits < 8, digits, digits - 16).float()
    if stage == 'unpack':
        return q
    w = (q.view(*scales.shape, 128) * scales.float().unsqueeze(-1)).flatten(1)
    if stage == 'dequant':
        return w
    return x.double() @ w.double().T


def metrics(actual, ref):
    ref = ref.double().flatten()
    diff = (actual.double().flatten() - ref).abs()
    peak = ref.abs().argmax()
    def relative(err, denominator):
        return float(err / denominator) if denominator else (0.0 if not err else float('inf'))
    return dict(max_abs=float(diff.max()), rel_l2=relative(diff.norm(), ref.norm()),
                peak_rel=relative(diff[peak], ref[peak].abs()), ref_peak=float(ref[peak].abs()))


def same_bytes(a, b):
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def verify(stage, k, n, seed, case):
    x, p, s, original = fixture(k, n, seed, case)
    ref = oracle(stage, x, p, s)
    rounded = ref.half()
    args = [v.to('npu:0') for v in (x, p, s)]
    op = getattr(torch.ops.k2_w4, stage)
    outputs = [op(*args) for _ in range(20)]
    torch.npu.synchronize()
    first = outputs[0].cpu()
    assert first.dtype == torch.float16 and first.shape == ref.shape
    assert torch.isfinite(first).all() and torch.isfinite(rounded).all()
    repeats = all(same_bytes(first, out.cpu()) for out in outputs[1:])
    impl = metrics(first, rounded)
    record = dict(stage=stage, k=k, n=n, case=case, seed=seed, impl=impl,
                  unrounded=metrics(first, ref), repeat20=repeats)
    if original is not None and stage in ('dot', 'gemv'):
        record['quantization'] = metrics(ref, x.double() @ original.double().T)
    print(json.dumps(record, allow_nan=False), flush=True)
    assert repeats, '20 calls differ'
    if stage in ('unpack', 'dequant'):
        assert same_bytes(first, rounded), 'incorrect unpack or dequant bits'
    else:
        assert impl['rel_l2'] <= 1e-3
        torch.testing.assert_close(first.double(), rounded.double(), rtol=1e-3, atol=2e-4)


def check(stage):
    n = 16 if stage == 'gemv' else 1
    for k in (1, 130):
        args = [torch.empty(shape, dtype=dtype, device='npu:0') for shape, dtype in
                [((1, k), torch.float16), ((n, (k+1)//2), torch.uint8), ((n, k//128+1), torch.float16)]]
        try:
            getattr(torch.ops.k2_w4, stage)(*args)
        except RuntimeError as err:
            if 'positive multiple of 128' not in str(err):
                raise
        else:
            raise AssertionError('tail K accepted')
        print(f'{stage}: rejected K={k} in host tiling')
    for seed in (31001, 31002):
        for case in BOUNDARY:
            verify(stage, 2304 if case == 'bytes' else 128, n, seed, case)
        for k, rows in SHAPES if stage == 'gemv' else ((2304, 1), (3072, 1)):
            verify(stage, k, rows, seed, 'random')
