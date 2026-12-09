#include "aclrtlaunch_c1b_probe.h"
#include <cstdint>

extern "C" int run(void* stream, void* x, void* p, void* s, void* y, void* parts,
                   void* codes, int32_t mode) {
    return ACLRT_LAUNCH_KERNEL(c1b_probe)(8, stream, x, p, s, y, parts, codes, mode);
}
