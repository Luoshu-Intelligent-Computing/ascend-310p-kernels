"""Fixed-shape differential probes. Times are in microseconds."""
import ctypes as ct
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch_npu


def metrics(got, ref):
    d = got.double() - ref
    return [d.abs().max().item(), (d.norm() / ref.norm()).item()]


def quantiles(seq):
    return [median(seq), sorted(seq)[math.ceil(.95 * len(seq)) - 1]]


def main():
    assert torch.npu.device_count() == 1
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    torch.manual_seed(31023)
    stream = torch.npu.current_stream().npu_stream
    fn = ct.CDLL(str(Path('build/libc1b.so').resolve())).run
    fn.argtypes = [ct.c_void_p] * 7 + [ct.c_int32]
    fn.restype = ct.c_int
    p = torch.randint(0, 256, (2304, 1152), dtype=torch.uint8)
    q = torch.stack((p & 15, p >> 4), -1).reshape(2304, 2304).short()
    q = torch.where(q < 8, q, q-16).double()
    nz = q.reshape(144, 16, 18, 8, 16).permute(0, 2, 3, 1, 4).contiguous().half()
    s = (torch.randint(1, 32, (2304, 18)).float() / 1024).half()
    pd, sd = (a.to('npu:0') for a in (p, s))
    x_real = (torch.randint(-16, 16, (16, 2304)).float()/16).half()
    event0, event1 = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for m in (1, 16):
        x = x_real.clone()
        x[m:] = 0
        ref = torch.einsum('mgk,ngk->ngm', x.double().reshape(16, 18, 128), q.reshape(2304, 18, 128))
        yref = (ref * s.double()[:, :, None]).sum(1).T.contiguous()
        cref = ref.reshape(144, 16, 18, 16).permute(0, 2, 3, 1).contiguous()
        xd = x.to('npu:0')
        yd, cd, hd = [torch.full(shape, float('nan'), dtype=ty, device='npu:0') for shape, ty in
                      [((16,2304),torch.float16), (cref.shape,torch.float32), (nz.shape,torch.float16)]]
        args = [stream] + [t.data_ptr() for t in (xd,pd,sd,yd,cd,hd)]

        def launch(mode):
            rc = fn(*args, mode)
            if rc:
                raise RuntimeError(f'launch {mode}: {rc}')

        torch.npu.synchronize()
        launch(8)
        torch.npu.synchronize()
        assert torch.equal(hd.cpu(), nz), 'decoded/reordered weight mismatch'
        cube = metrics(cd.cpu(), cref)
        assert cube[0] == 0, ('group partials', cube)
        cube_full = metrics(cd.cpu().double().sum(1), cref.sum(1))
        for mode in range(8):
            yd.fill_(float('nan')); torch.npu.synchronize(); launch(mode); torch.npu.synchronize()
            got = yd.cpu()
            assert torch.equal(got, yref.half()), ('output', mode, metrics(got, yref))
        result = dict(m=m, cube=cube, cube_full=cube_full, final=metrics(got, yref),
                      decoded_sum=nz.double().sum().item(), samples=51)
        print('VERIFIED', json.dumps(result), flush=True)
        raw = {}
        for clock in ('event', 'wall'):
            def timed(mode):
                if clock == 'event':
                    event0.record(); launch(mode); event1.record(); event1.synchronize()
                    return event0.elapsed_time(event1) * 1000
                start = perf_counter_ns(); launch(mode); torch.npu.synchronize()
                return (perf_counter_ns() - start) / 1000

            for mode in range(8):
                for _ in range(3):
                    timed(mode)
            rows = []
            for i in range(51):
                row = {}
                for j in range(7):
                    mode = 1 + (i+j) % 7
                    order = (0,mode) if (i+j)%2 else (mode,0)
                    pair = {v:timed(v) for v in order}
                    row[mode] = [pair[0],pair[mode]]
                rows.append(row)
            raw[clock] = rows
            sample = lambda row,k: (row[k][1]-row[k][0])/4
            stages = {name:quantiles([sample(r,k) for r in rows]) for k,name in enumerate(
                ('decode','repack','copy','cube','return','tail'),1)}
            stages['serial'] = quantiles([r[7][0] for r in rows])
            stages['overlap'] = quantiles([r[7][1] for r in rows])
            stages['ratio_p50'] = stages['overlap'][0]/max(stages['decode'][0],stages['cube'][0])
            result[clock] = stages
            print('TIMES',m,clock,json.dumps(stages), flush=True)
        Path(f'samples-m{m}.json').write_text(json.dumps({'result':result,'pairs':raw}))


if __name__ == '__main__':
    main()
