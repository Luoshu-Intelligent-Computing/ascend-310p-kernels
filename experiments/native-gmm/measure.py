"""One stock operator, four independent timing series; all times in us."""
import csv
import json
from itertools import accumulate
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch_npu
from torch_npu import profiler as prof

from routes import SHAPES, routes


def emit(path, row):
    with open(path, 'a') as f:
        print(json.dumps(row, allow_nan=False), file=f)


def profile(call, label):
    for metric in ('Memory', 'MemoryL0', 'MemoryUB', 'PipeUtilization', 'ResourceConflictRatio'):
        out = Path('pmu') / label / metric
        cfg = prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1,
                                       aic_metrics=getattr(prof.AiCMetrics, metric), data_simplification=False)
        with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                          experimental_config=cfg, on_trace_ready=prof.tensorboard_trace_handler(str(out))):
            call(); torch.npu.synchronize()
        for path in out.rglob('op_summary*.csv'):
            with path.open(newline='') as f:
                for row in csv.DictReader(f):
                    if row['OP Type'] == 'QuantGroupedMatmulDequant':
                        emit('pmu.jsonl', dict(label=label, metric=metric, row=row))


def reference(x, w, scale, ids, ns):
    xf = x.float()
    sx = xf.abs().amax(dim=1, keepdim=True) / 127
    q = (xf / sx).round().clamp(-127, 127)
    start = 0
    parts = []
    for i, m in zip(ids, ns):
        stop = start + m
        parts.append((q[start:stop] @ w[i].float().T) * sx[start:stop] * scale[i])
        start = stop
    return torch.cat(parts)


def verified(y, ref):
    host = y.cpu()
    assert host.dtype == torch.float16 and host.shape == ref.shape
    d = host.float() - ref
    l2 = float(d.norm() / ref.norm())
    peak = float(d.abs().max() / ref.abs().max())
    if not (l2 <= 5e-4 and peak <= 1e-3):
        raise ValueError(f'FP32 reference failed: rel_l2={l2} peak_relative={peak}')
    return host, [l2, peak]


def measure(key, call, ref, group_list, profiles=False):
    print('CASE', key, flush=True)
    r, g = key['r'], key['g']
    ws = key['ws']
    rotate = ws == 'rotate'
    if ws in ('rotate', 'hot'):
        # Identical logical matrices in disjoint NZ storage, identical metadata copy cost.
        lists = torch.tensor([[0]*i + [r]*(g-i) for i in range(g)], dtype=torch.int64).npu()
    gold, err = verified(call(), ref)
    if profiles:
        profile(call, f"{key['shape']}-r{r}-a{key['a']}")
    for mode in ('eager', 'graph'):
        if mode == 'graph':
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                captured = call()

            def invoke():
                graph.replay()
                return captured
        else:
            invoke = call
        for clock in ('event', 'wall'):
            times = []
            begin, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
            begin.record(); end.record(); end.synchronize()
            previous = invoke()
            for i in range(max(51, g) if ws in ('hot', 'rotate') else 51):
                # Check the immediately preceding output against the FP32-gated tensor
                # before *each* timed launch, not inside the measured interval.
                assert torch.equal(previous.cpu(), gold), (key, mode, clock, i)
                if ws in ('rotate', 'hot'):
                    group_list.copy_(lists[i % g if rotate else 0]); torch.npu.synchronize()
                if clock == 'event':
                    begin.record(); previous = invoke(); end.record(); end.synchronize()
                    times.append(1000 * begin.elapsed_time(end))
                else:
                    t = perf_counter_ns(); previous = invoke(); torch.npu.synchronize()
                    times.append((perf_counter_ns()-t)/1000)
            assert torch.equal(previous.cpu(), gold)
            emit('samples.jsonl', dict(**key, mode=mode, clock=clock, errors=err, us=times))
            print('TIME', mode, clock, len(times), median(times), flush=True)


def sweep(name, k, n, g):
    w = torch.randint(-31, 32, (g, n, k), dtype=torch.int8)
    scale = torch.randint(1, 9, (g, n)).float()/1024
    # Fractional off-grid activations, row-specific maxima exactly representable in FP16.
    x = torch.randint(-500, 501, (4096, k)).float()/4
    x[:, 0] = 127
    x = (x * torch.randint(1, 5, (4096, 1)).float().exp2()/512).half()
    xd = x.npu()

    def nz(w):
        result = torch_npu.npu_format_cast(w.npu(), 29)
        assert torch_npu.get_npu_format(result) == 29
        return result

    wd, sd = nz(w), scale.npu()

    def case(r, dist, layout, ids, ns, ws, wg, sg, ng):
        sizes = [0]*ng
        for i, m in zip(ids, ns):
            sizes[i] = m
        gl = torch.tensor(list(accumulate(sizes)), dtype=torch.int64).npu()
        xx = xd[:r]

        def call():
            return torch_npu.npu_quant_grouped_matmul_dequant(x=xx, quantized_weight=wg,
                    weight_scale=sg, group_list=gl, quant_mode='pertoken')

        key = dict(shape=name, k=k, n=n, g=ng, r=r, a=len(ids), dist=dist, layout=layout, ws=ws)
        ref = reference(x[:r], w, scale, ids, ns)
        pmu = name == 'routed13' and r == 1024 and len(ids) in (1, 256) and (
            dist, layout, ws) == ('uniform', 'prefix', 'resident')
        measure(key, call, ref, gl, pmu)

    for r, dist, layout, ids, ns in routes(g):
        case(r, dist, layout, ids, ns, 'resident', wd, sd, g)
        if len(ids) == 8 and layout == 'prefix' and dist == 'uniform':
            case(r, dist, layout, ids, ns, 'trim', nz(w[:8]), sd[:8], 8)
    if g > 1:
        del wd
        wd = nz(w[:1].expand_as(w).contiguous())
        sd = scale[:1].expand_as(scale).contiguous().npu()
        for r in (1024, 4096):
            for ws in ('hot', 'rotate'):
                case(r, 'uniform', 'prefix', [0], [r], ws, wd, sd, g)


if __name__ == '__main__':
    assert Path('/dev/davinci1').exists() and not Path('/dev/davinci0').exists()
    torch.npu.set_device(0)
    assert torch.npu.device_count() == 1 and torch.npu.get_device_name(0) == 'Ascend310P3'
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(4)
    torch.manual_seed(310)
    with torch.inference_mode():
        for shape in SHAPES:
            sweep(*shape)
