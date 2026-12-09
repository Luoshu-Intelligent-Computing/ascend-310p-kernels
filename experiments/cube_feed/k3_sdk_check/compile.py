"""Run inside the pinned, device-free measurement container; print one TSV row per object."""
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

root = Path('/usr/local/Ascend/cann-9.2.1/x86_64-linux')
tools = root / 'ccec_compiler/bin'
includes = ('', 'include', 'impl/adv_api', 'impl/basic_api', 'impl/c_api', 'impl/basic_api/reg_compute',
            'impl/simt_api', 'impl/utils', 'include/adv_api', 'include/basic_api', 'include/aicpu_api',
            'include/c_api', 'include/basic_api/reg_compute', 'include/simt_api', 'include/utils')
compiler = [tools / 'bisheng', *(f'-I{root / "asc" / i}' for i in includes), '-std=c++17', '-O3',
            f'-I{root}/tikcpp/tikcfw', f'-I{root}/tikcpp/tikcfw/interface', f'-I{root}/tikcpp/tikcfw/impl',
            '-DNDEBUG', '--cce-aicore-only', '--cce-aicore-lang',
            '-include', root / '../include/version/asc_devkit_version.h', '-c', Path(__file__).with_name('path.cpp')]
cases = [(s, d, 'half', 'BLOCK') for s in ('VECIN', 'VECCALC', 'VECOUT') for d in ('A1', 'B1')]
cases += [('VECIN', 'A1', t, 'BLOCK') for t in ('int8_t', 'uint8_t', 'int16_t', 'uint16_t', 'int32_t',
          'uint32_t', 'int64_t', 'uint64_t', 'float', 'double', 'bfloat16_t')]
cases += [('VECIN', 'A1', 'half', kind) for kind in ('PAD', 'PAD_EXT', 'COUNT')]
cases += [('VECIN', d, 'half', kind) for d in ('A2', 'B2') for kind in ('BLOCK', 'LOAD')]
cases += [(s, d, 'half', 'LOAD') for s, d in [('A1', 'A2'), ('B1', 'B2')]]
cases += [(s, 'VECIN', 'half', 'BLOCK') for s in ('A1', 'B1', 'CO2')]
cases += [('CO1', d, 'float', 'MATRIX') for d in ('CO2', 'VECIN')]
cases += [('CO2', 'GM', 'float', 'TO_GM'), ('VECIN', 'VECCALC', 'half', 'BLOCK'),
          ('VECCALC', 'VECOUT', 'half', 'BLOCK')]

assert not list(Path('/dev').glob('davinci[0-9]*'))
jobs = [('dav-m200', *case) for case in cases]
jobs.append(('dav-m200-vec', 'VECIN', 'A1', 'half', 'BLOCK'))
print('arch\tsrc\tdst\ttype\tcall\trc\tmove_or_first_error', flush=True)
with TemporaryDirectory() as work:
    obj = Path(work) / 'probe.o'
    for arch, src, dst, dtype, call in jobs:
        run = subprocess.run([*compiler, f'--cce-aicore-arch={arch}', f'-DK3_SRC={src}', f'-DK3_DST={dst}', f'-DK3_TYPE={dtype}',
                              f'-DK3_{call}', '-o', obj], text=True, capture_output=True)
        if run.returncode:
            detail = next(line.strip() for line in run.stderr.splitlines() if 'error:' in line)
        else:
            asm = subprocess.check_output([tools / 'llvm-objdump', '-d', obj], text=True)
            assert '<probe$local>:' in asm, asm
            moves = re.findall(r'\b(?:mov(?:e)?_|load_|copy_)[\w.]+', asm, re.I)
            detail = ','.join(dict.fromkeys(moves)) or 'no move/load/copy mnemonic'
        print(arch, src, dst, dtype, call, run.returncode, detail, sep='\t', flush=True)
