#include "kernel_operator.h"

using namespace AscendC;

// One translation unit per case. Never launch: the operands have no producer.
extern "C" __global__ __aicore__ void probe(GM_ADDR output) {
    LocalTensor<K3_TYPE> src(TPosition::K3_SRC, 512, 512);
    DataCopyParams p{1, 1, 0, 0};
#if defined(K3_TO_GM)
    GlobalTensor<K3_TYPE> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ K3_TYPE*>(output));
#else
    LocalTensor<K3_TYPE> dst(TPosition::K3_DST, 1024, 512);
#endif
#if defined(K3_PAD)
    DataCopyPad(dst, src, p, Nd2NzParams{});
#elif defined(K3_PAD_EXT)
    DataCopyPad(dst, src, DataCopyExtParams{}, Nd2NzParams{});
#elif defined(K3_LOAD)
    LoadData(dst, src, LoadData2DParams{0, 1, 1, 0, 0, false, 0});
#elif defined(K3_MATRIX)
    DataCopyEnhancedParams mode;
    mode.blockMode = BlockMode::BLOCK_MODE_MATRIX;
    DataCopy(dst, src, p, mode);
#elif defined(K3_COUNT)
    DataCopy(dst, src, uint32_t(32 / sizeof(K3_TYPE)));
#else
    DataCopy(dst, src, p);
#endif
}
