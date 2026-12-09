#include "kernel_operator.h"
#include "tiling.h"
using namespace AscendC;

__aicore__ inline void init_pairs(LocalTensor<uint64_t> t) {
    for (int i=0; i<16; ++i) {
        // Exact binary16 encodings of the signed high nibble, replicated in both pairs.
        uint64_t four = i<4 ? 0x420040003c000000ULL : i<8 ? 0x4700460045004400ULL :
                        i<12 ? 0xc500c600c700c800ULL : 0xbc00c000c200c400ULL;
        uint64_t hi = ((four >> (16*(i%4))) & 0xffff)*0x0001000000010000ULL;
        t.SetValue(8*i,   hi|0x00003c0000000000ULL);
        t.SetValue(8*i+1, hi|0x0000420000004000ULL);
        t.SetValue(8*i+2, hi|0x0000450000004400ULL);
        t.SetValue(8*i+3, hi|0x0000470000004600ULL);
        t.SetValue(8*i+4, hi|0x0000c7000000c800ULL);
        t.SetValue(8*i+5, hi|0x0000c5000000c600ULL);
        t.SetValue(8*i+6, hi|0x0000c2000000c400ULL);
        t.SetValue(8*i+7, hi|0x0000bc000000c000ULL);
    }
    pipe_barrier(PIPE_ALL);
}

__aicore__ inline void decode(LocalTensor<half> h, LocalTensor<uint8_t> b,
    LocalTensor<int32_t> idx, LocalTensor<uint32_t> pairs, int k) {
    Cast(h, b, RoundMode::CAST_NONE, k/2);
    pipe_barrier(PIPE_V);
    Muls(h, h, half(4), k/2);
    pipe_barrier(PIPE_V);
    Cast(idx, h, RoundMode::CAST_RINT, k/2);
    pipe_barrier(PIPE_V);
    Gather(h.ReinterpretCast<uint32_t>(), pairs, idx.ReinterpretCast<uint32_t>(), 0, k/2);
    pipe_barrier(PIPE_V);
}

template<bool Diagnostic>
__aicore__ inline void compute(GM_ADDR x, GM_ADDR packed, GM_ADDR scales, GM_ADDR y,
    int k, int tiles, int stage, int control) {
    constexpr int slabRows = 8;
    const int rows = stage == k2::Gemv ? k2::Rows : 1;
    const int slab = stage == k2::Gemv ? slabRows : 1;
    const int groups = k/k2::Group, stride = (groups+7)/8*8;
    const int bytes = rows*k/2, count = rows*groups;
    const int first = GetBlockIdx(), step = GetBlockNum();
    if (first >= tiles) return;
    if constexpr (Diagnostic) { if (control >= 8 && first != control-8) return; }
    const bool resident = Diagnostic && control == 1, ioOnly = Diagnostic && control == 2;
    GlobalTensor<uint8_t> gp;
    GlobalTensor<half> gx, gs, gy;
    gp.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(packed));
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(x));
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(scales));
    gy.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y));
    TPipe pipe;
    TBuf<TPosition::VECCALC> pairs, banks, halves, activation, tmp, s16, s32, sums, padded, offsets, result;
    pipe.InitBuffer(pairs, 1024);
    pipe.InitBuffer(banks, 2*bytes);
    pipe.InitBuffer(halves, 2*slab*k);
    pipe.InitBuffer(activation, 2*slab*k);
    pipe.InitBuffer(tmp, stage == k2::Dequant ? 4*k : 2*slab*k);
    pipe.InitBuffer(s16, 2*rows*stride);
    pipe.InitBuffer(s32, 4*rows*stride);
    pipe.InitBuffer(sums, 4*(count+8));
    pipe.InitBuffer(padded, 4*rows*stride);
    pipe.InitBuffer(offsets, 4*rows*stride);
    pipe.InitBuffer(result, 4*k2::Rows);
    auto b=banks.Get<uint8_t>(); auto h=halves.Get<half>(); auto a=activation.Get<half>();
    auto w=tmp.Get<float>(); auto g=sums.Get<float>(); auto s=s32.Get<float>(); auto r=result.Get<float>();
    auto idx=offsets.Get<uint32_t>();
    init_pairs(pairs.Get<uint64_t>());
    if (stage >= k2::Dot) {
        // Gather after scale restores 32-byte row alignment for the last reduction.
        for (int i=0; i<rows; ++i) for (int j=0; j<stride; ++j)
            idx.SetValue(i*stride+j, 4*(j<groups ? i*groups+j : count));
        g.SetValue(count, 0.0f);
        DataCopy(a, gx, k);
        pipe_barrier(PIPE_ALL);
        for (int i=1; i<slab; ++i) Adds(a[i*k], a, half(0), k);
        Duplicate(r, 0.0f, k2::Rows);
        pipe_barrier(PIPE_ALL);
    }
    DataCopy(b, gp[first*bytes], bytes);
    for (int tile=first; tile<tiles; tile+=step) {
        const int bank = resident ? 0 : (tile/step)&1;
        if (stage == k2::Gemv && (!resident || tile == first)) {
            DataCopy(s16.Get<half>(), gs[tile*count], count);
            pipe_barrier(PIPE_ALL);
            Cast(s, s16.Get<half>(), RoundMode::CAST_NONE, count);
        } else if (stage == k2::Dot) {
            for (int j=0; j<groups; ++j) s.SetValue(j, static_cast<float>(gs.GetValue(j)));
        }
        pipe_barrier(PIPE_ALL);
        if (!resident && tile+step<tiles) DataCopy(b[(1-bank)*bytes], gp[(tile+step)*bytes], bytes);
        if (!ioOnly) {
            for (int i=0; i<rows; i+=slab) {
                decode(h, b[bank*bytes+i*k/2], tmp.Get<int32_t>(), pairs.Get<uint32_t>(), slab*k);
                if (stage < k2::Dot) {
                    if (stage == k2::Dequant) {
                        Cast(w, h, RoundMode::CAST_NONE, k);
                        pipe_barrier(PIPE_V);
                        for (int j=0; j<groups; ++j)
                            Muls(w[j*k2::Group], w[j*k2::Group], static_cast<float>(gs.GetValue(j)), k2::Group);
                        pipe_barrier(PIPE_V);
                        Cast(h, w, RoundMode::CAST_NONE, k);
                    }
                    pipe_barrier(PIPE_ALL);
                    DataCopy(gy, h, k);
                    pipe_barrier(PIPE_ALL);
                    return;
                }
                // Fold both 64-lane halves of every group into the same FP32 lanes.
                const int repeats = slab*groups;
                Duplicate(w, 0.0f, repeats*64);
                pipe_barrier(PIPE_V);
                const BinaryRepeatParams rep{1,1,1,8,8,8};
                MulAddDst(w, h, a, 64, repeats, rep);
                pipe_barrier(PIPE_V);
                MulAddDst(w, h[64], a[64], 64, repeats, rep);
                pipe_barrier(PIPE_V);
                WholeReduceSum(g[i*groups], w, 64, repeats, 1, 1, 8);
                pipe_barrier(PIPE_V);
            }
            Mul(g, g, s, count);
            pipe_barrier(PIPE_V);
            Gather(padded.Get<float>(), g, idx, 0, rows*stride);
            pipe_barrier(PIPE_V);
            WholeReduceSum(r, padded.Get<float>(), groups, rows, 1, 1, stride/8);
            pipe_barrier(PIPE_V);
        }
        if (!resident || tile+step >= tiles) {
            Cast(h, r, RoundMode::CAST_NONE, k2::Rows);
            pipe_barrier(PIPE_ALL);
            DataCopy(gy[(resident ? first : tile)*k2::Rows], h, k2::Rows);
            pipe_barrier(PIPE_ALL);
        }
    }
}

extern "C" __global__ __aicore__ void k2_w4(GM_ADDR x, GM_ADDR p, GM_ADDR s, GM_ADDR y,
    int32_t k, int32_t tiles, int32_t stage) {
    compute<false>(x,p,s,y,k,tiles,stage,0);
}

extern "C" __global__ __aicore__ void k2_profile(GM_ADDR x, GM_ADDR p, GM_ADDR s, GM_ADDR y,
    int32_t k, int32_t tiles, int32_t control) {
    compute<true>(x,p,s,y,k,tiles,k2::Gemv,control);
}
