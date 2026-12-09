"""Read ACL attributes, then obtain one op_summary per PMU group using only stock ops."""
import csv
import ctypes as C
from pathlib import Path

import torch
import torch_npu
from torch_npu import profiler as prof

assert Path('/dev/davinci1').exists() and not Path('/dev/davinci0').exists()
torch.npu.set_device(0)
assert torch.npu.device_count() == 1 and torch.npu.get_device_name(0) == 'Ascend310P3'
acl = C.CDLL('libascendcl.so')
for api, result, fields in [
    ('aclrtGetDeviceCapability', C.c_int32, [(1, 'TSCPU_TASK_UPDATE_SUPPORT_AIC_AIV'),
                                            (21, 'SYSTEM_MEMQ_EVENT_CROSS_DEV')]),
    ('aclrtGetDeviceInfo', C.c_int64, [(1, 'AICPU_CORE_NUM'), (101, 'AICORE_CORE_NUM'),
        (102, 'CUBE_CORE_NUM'), (201, 'VECTOR_CORE_NUM'), (204, 'UBUF_PER_VECTOR_CORE'),
        (301, 'TOTAL_GLOBAL_MEM_SIZE'), (302, 'L2_CACHE_SIZE'), (402, 'PHY_CHIP_ID'), (601, 'NPU_ARCH')]),
    ('aclGetDeviceCapability', C.c_int64, [(0, 'AI_CORE_NUM'), (1, 'VECTOR_CORE_NUM'), (2, 'L2_SIZE')]),
]:
    fn = getattr(acl, api)
    fn.argtypes = [C.c_int32, C.c_int32, C.POINTER(result)]
    fn.restype = C.c_int32
    for key, name in fields:
        value = result(-1)
        rc = fn(0, key, C.byref(value))
        print('ACL', api, key, name, rc, value.value if rc == 0 else 'N/A', flush=True)
        if rc == 507033:
            raise RuntimeError('INVALID: 507033')

x = torch.ones((256, 256), dtype=torch.float16, device='npu:0')


def workload():
    y = torch.mm(x, x)
    torch.add(y, x)
    torch.npu.synchronize()


if __name__ == '__main__':
    workload()
    for group in ('Memory', 'MemoryL0', 'MemoryUB', 'PipeUtilization', 'ResourceConflictRatio'):
        out = Path('/work') / group
        config = prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1,
                                          aic_metrics=getattr(prof.AiCMetrics, group), data_simplification=False)
        with prof.profile(activities=[prof.ProfilerActivity.CPU, prof.ProfilerActivity.NPU],
                          experimental_config=config, on_trace_ready=prof.tensorboard_trace_handler(str(out))):
            workload()
        path, = out.rglob('op_summary*.csv')
        with path.open(newline='') as f:
            reader = csv.DictReader(f)
            print('CSV', path.relative_to('/work'), ','.join(reader.fieldnames), flush=True)
            metrics = reader.fieldnames[reader.fieldnames.index('total_cycles') + 1:]
            for row in reader:
                print('PMU', group, row['OP Type'], row['Task Type'], row['total_cycles'],
                      ','.join(row[k] for k in metrics), flush=True)
