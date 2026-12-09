#!/usr/bin/env bash
# Replay C1 stage 0 on the measurement image. No device or driver mounts.
set -euo pipefail
ssh -o BatchMode=yes ychy-a2 'podman run -i --rm --pull=never --read-only --network none --entrypoint bash quay.io/ascend/vllm-ascend@sha256:e0e9b3bee1b50fec0b2dec802fa458b1ce0cc428521a41007735d1b85b3732c4 -se' <<'AUDIT'
set -euo pipefail
cd /usr/local/Ascend/cann-9.2.1
test ! -e /dev/davinci0 && test ! -e /dev/davinci1 || exit 1
cc=tools/bisheng_compiler/lib/clang/15.0.5/include/cce_aicore_intrinsics.h
grep -nE 'void (copy_ubuf_to_cbuf|load_(cbuf|gm)_to_c[ab])\(' "$cc"
cd x86_64-linux
basic=asc/impl/basic_api
mm=asc/impl/adv_api/detail/matmul
excerpt() {
    printf '\n%s\n' "$1"
    nl -ba "$1" | sed -n "$2"
}
excerpt "$basic/kernel_operator_data_copy_intf_impl.h" '1041,1069p'
excerpt "$basic/dav_m200/kernel_operator_data_copy_impl.h" '61,91p;114,150p;509,552p'
excerpt "$basic/dav_m200/kernel_operator_mm_impl.h" '43,121p;145,154p;411,443p'
excerpt "$basic/kernel_operator_mm_load2d_impl.h" '42,55p'
excerpt "$mm/matmul_impl_base.h" '460,465p;570,575p;608,613p'
excerpt "$mm/utils/matmul_utils.h" '214,248p'
excerpt "$mm/stage/split/load_to_l0b/load_to_l0b_load2d.h" '48,75p;79,97p'
python3 - <<'PY'
from configparser import ConfigParser

config = ConfigParser(interpolation=None, strict=False)
with open('data/platform_config/Ascend310P3.ini') as f:
    config.read_file(f)
assert config['version']['NpuArch'] == '2002'
cores = config.getint('SoCInfo', 'ai_core_cnt')
l1 = config.getint('AICoreSpec', 'l1_size')
print(f'AI cores={cores}, L1/core={l1} B, aggregate upper bound={cores*l1} B')
for dtype, size in [('FP16', 2), ('INT8', 1)]:
    b = 2304 * 2304 * size
    print(f'{dtype}: B={b} B, B/core={b//cores} B, GM round trip={2*b} B, '
          f'serial model at 100 GB/s={2*b/100000:.5f} us')
PY
AUDIT
