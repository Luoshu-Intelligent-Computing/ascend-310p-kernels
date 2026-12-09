"""Prospective working-set check at R=A=M=1; not part of the fit."""
from pathlib import Path

import torch
import torch_npu

from measure import measure, reference
from routes import SHAPES


def pair(name, k, n, g):
    w = torch.randint(-31, 32, (1,n,k), dtype=torch.int8)
    s = torch.randint(1, 9, (1,n)).float()/1024
    x = torch.randint(-500, 501, (1,k)).float()/4
    x[:, 0] = 127
    x = (x/64).half()
    ref = reference(x, w, s, [0], [1])
    wd = torch_npu.npu_format_cast(w.expand(g,-1,-1).contiguous().npu(), 29)
    assert torch_npu.get_npu_format(wd) == 29
    xd, sd = x.npu(), s.expand(g,-1).contiguous().npu()
    gl = torch.ones(g, dtype=torch.int64).npu()

    def call():
        return torch_npu.npu_quant_grouped_matmul_dequant(x=xd, quantized_weight=wd,
                weight_scale=sd, group_list=gl, quant_mode='pertoken')

    for ws in ('hot', 'rotate'):
        key = dict(shape=name, k=k, n=n, g=g, r=1, a=1, dist='ones', layout='prefix', ws=ws)
        measure(key, call, ref, gl)


if __name__ == '__main__':
    assert Path('/dev/davinci1').exists() and not Path('/dev/davinci0').exists()
    torch.npu.set_device(0)
    assert torch.npu.device_count() == 1 and torch.npu.get_device_name(0) == 'Ascend310P3'
    torch.npu.config.allow_internal_format = True
    torch.set_num_threads(4)
    torch.manual_seed(311)
    with torch.inference_mode():
        for shape in SHAPES:
            if shape[-1] > 1:
                pair(*shape)
