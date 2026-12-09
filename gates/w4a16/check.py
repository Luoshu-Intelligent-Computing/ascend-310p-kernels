"""Run one K2 G0 layer in the pinned die1 container. Any failure exits nonzero."""
import argparse
import sys
from pathlib import Path

import torch
import torch_npu

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'ops' / 'w4a16'))
from test_layers import check


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('unpack', 'dequant', 'dot', 'gemv'))
    parser.add_argument('library', type=Path)
    args = parser.parse_args()
    if torch.npu.device_count() != 1:
        raise RuntimeError('expected exactly one visible die')
    torch.npu.set_device(0)
    torch.set_num_threads(4)
    print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name(0))
    torch.ops.load_library(str(args.library.resolve()))
    check(args.stage)
