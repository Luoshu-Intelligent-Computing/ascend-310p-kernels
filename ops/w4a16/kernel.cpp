#include "kernel_operator.h"
#include "tiling.h"
using namespace AscendC;

// Each 16-bit table entry holds two signed INT8 lanes in K order.
__aicore__ inline void init_pairs(LocalTensor<uint64_t> table) {
    for (int hi = 0; hi < 16; ++hi) {
        uint64_t high = uint8_t((hi ^ 8) - 8) * 0x0100010001000100ULL;
        table.SetValue(4*hi,   high | 0x0003000200010000ULL);
        table.SetValue(4*hi+1, high | 0x0007000600050004ULL);
        table.SetValue(4*hi+2, high | 0x00fb00fa00f900f8ULL);
        table.SetValue(4*hi+3, high | 0x00ff00fe00fd00fcULL);
    }
    pipe_barrier(PIPE_ALL);
}

template<bool Profile>
__aicore__ inline void compute(GM_ADDR x, GM_ADDR packed, GM_ADDR scales,
    GM_ADDR y, int32_t k, int32_t tiles, int32_t stage, int prefix) {
    if constexpr (Profile) { if (prefix == 0) return; }
    const k2::Tiling t{k, tiles, stage};
    const int rows = stage == k2::Gemv ? k2::Rows : 1;
    GlobalTensor<uint8_t> gp;
    GlobalTensor<half> gx, gs, gy;
    gp.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(packed));
    gx.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(x));
    gs.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(scales));
    gy.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(y));
    TPipe pipe;
    TBuf<TPosition::VECCALC> bytes, codes, halves, activation, weights, scratch, sum, accum;
    TBuf<TPosition::VECCALC> pairs;
    pipe.InitBuffer(pairs, 512);
    TBuf<TPosition::VECCALC> scale16, scale32;
    const int groups = k/k2::Group;
    pipe.InitBuffer(scale16, k2::Rows*groups*2);
    pipe.InitBuffer(scale32, k2::Rows*groups*4);
    const int tileBytes = rows*(k/2);
    pipe.InitBuffer(bytes, stage == k2::Gemv ? 2*tileBytes : tileBytes);
    pipe.InitBuffer(codes, k);
    pipe.InitBuffer(halves, k*2);
    pipe.InitBuffer(activation, k*4);
    pipe.InitBuffer(weights, k*4);
    pipe.InitBuffer(scratch, k*4);
    pipe.InitBuffer(sum, 32);
    pipe.InitBuffer(accum, k2::Rows*4);
    auto b = bytes.Get<uint8_t>();
    auto c = codes.Get<int8_t>();
    auto h = halves.Get<half>();
    auto a = activation.Get<float>();
    auto w = weights.Get<float>();
    auto r = accum.Get<float>();
    init_pairs(pairs.Get<uint64_t>());
    if (stage >= k2::Dot) {
        DataCopy(h, gx, k);
        pipe_barrier(PIPE_ALL);
        Cast(a, h, RoundMode::CAST_NONE, k);
        Duplicate(r, 0.0f, k2::Rows);
        pipe_barrier(PIPE_ALL);
    }
    // Independent leave-decode-out control: reuse valid INT8 lanes in UB.
    if constexpr (Profile) {
        if (prefix == 6) { DataCopy(c.ReinterpretCast<uint8_t>(), gp, k); pipe_barrier(PIPE_ALL); }
    }
    if (stage == k2::Gemv && GetBlockIdx() < t.tiles) {
        DataCopy(b, gp[GetBlockIdx()*tileBytes], tileBytes);
    }
    for (int tile = GetBlockIdx(); tile < t.tiles; tile += GetBlockNum()) {
        const int bank = (tile/GetBlockNum()) & 1;
        // A whole GEMV tile has a multiple of 16 scales, even at K=128.
        if (stage == k2::Gemv) {
            const int count = k2::Rows*groups;
            DataCopy(scale16.Get<half>(), gs[tile*count], count);
            pipe_barrier(PIPE_ALL);
            Cast(scale32.Get<float>(), scale16.Get<half>(), RoundMode::CAST_NONE, count);
            pipe_barrier(PIPE_ALL);
            // Both the current bank and scales are ready. MTE2 can now fill
            // the other bank while Vector starts decoding this tile.
            const int next = tile+GetBlockNum();
            if (next < t.tiles) DataCopy(b[(1-bank)*tileBytes], gp[next*tileBytes], tileBytes);
        }
        for (int i = 0; i < rows; ++i) {
            const int row = tile*rows+i;
            auto packedRow = b[stage == k2::Gemv ? bank*tileBytes+i*(k/2) : 0];
            if (stage != k2::Gemv) {
                DataCopy(packedRow, gp[row*(k/2)], k/2);
                pipe_barrier(PIPE_ALL);
            }
            if constexpr (Profile) { if (prefix == 1) continue; }
            if (!Profile || prefix != 6) {
                const int m = k/2;
                Cast(h, packedRow, RoundMode::CAST_NONE, m);
                pipe_barrier(PIPE_V);
                Add(h, h, h, m);  // Gather offsets are bytes, not entries.
                pipe_barrier(PIPE_V);
                Cast(scratch.Get<int32_t>(), h, RoundMode::CAST_RINT, m);
                pipe_barrier(PIPE_V);
                Gather(c.ReinterpretCast<uint16_t>(), pairs.Get<uint16_t>(), scratch.Get<uint32_t>(), 0, m);
                pipe_barrier(PIPE_V);
            }
            Cast(h, c, RoundMode::CAST_NONE, k);
            pipe_barrier(PIPE_V);
            if constexpr (Profile) { if (prefix == 2) continue; }
            if (stage != k2::Unpack) {
                Cast(w, h, RoundMode::CAST_NONE, k);
                pipe_barrier(PIPE_V);
                for (int j = 0; j < k; j += k2::Group) {
                    const float scale = stage == k2::Gemv ? scale32.Get<float>().GetValue(i*groups+j/k2::Group)
                        : static_cast<float>(gs.GetValue((row*k+j)/k2::Group));
                    Muls(w[j], w[j], scale, k2::Group);
                }
                pipe_barrier(PIPE_V);
                if (stage == k2::Dequant) Cast(h, w, RoundMode::CAST_NONE, k);
            }
            if constexpr (Profile) { if (prefix == 3) continue; }
            if (stage < k2::Dot) {
                pipe_barrier(PIPE_ALL);
                DataCopy(gy, h, k);
            } else {
                Mul(w, w, a, k);
                pipe_barrier(PIPE_V);
                ReduceSum(sum.Get<float>(), w, scratch.Get<float>(), k);
                pipe_barrier(PIPE_ALL);
                r.SetValue(i, sum.Get<float>().GetValue(0));
            }
            if (stage != k2::Gemv) pipe_barrier(PIPE_ALL);
        }
        if constexpr (Profile) { if (prefix < 5) continue; }
        if (stage >= k2::Dot) {
            // r[i] has a single scalar writer; only the tile cast reads it.
            if (stage == k2::Gemv) pipe_barrier(PIPE_ALL);
            Cast(h, r, RoundMode::CAST_NONE, k2::Rows);
            pipe_barrier(PIPE_ALL);
            DataCopy(gy[tile*k2::Rows], h, k2::Rows);
            pipe_barrier(PIPE_ALL);
        }
    }
}

extern "C" __global__ __aicore__ void k2_w4(GM_ADDR x, GM_ADDR packed, GM_ADDR scales,
    GM_ADDR y, int32_t k, int32_t tiles, int32_t stage) {
    compute<false>(x, packed, scales, y, k, tiles, stage, 5);
}

extern "C" __global__ __aicore__ void k2_profile(GM_ADDR x, GM_ADDR packed, GM_ADDR scales,
    GM_ADDR y, int32_t k, int32_t tiles, int32_t prefix) {
    compute<true>(x, packed, scales, y, k, tiles, k2::Gemv, prefix);
}
