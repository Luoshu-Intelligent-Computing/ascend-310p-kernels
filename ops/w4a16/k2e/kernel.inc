// Preserve a 32-byte prefix by advancing the next UB destination one block.
// Every full-size DMA/Gather still executes. Only the epilogue observes sink.
template<bool Decode>
__aicore__ inline void k2e_probe(GM_ADDR packed, GM_ADDR mode, GM_ADDR output, int k, int tiles) {
    const int first=GetBlockIdx(), step=GetBlockNum(), rounds=tiles/step;
    const int bytes=k2::Rows*k/2, bankBytes=bytes+32*(rounds/2);
    GlobalTensor<uint8_t> gp, go;
    gp.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(packed));
    go.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(output));
    TPipe pipe;
    TBuf<TPosition::VECCALC> banks, halves, idx, pairs;
    pipe.InitBuffer(banks, 2*bankBytes);
    if constexpr (Decode) {
        pipe.InitBuffer(halves, 16*k+64*rounds);
        pipe.InitBuffer(idx, 16*k);
        pipe.InitBuffer(pairs, 1024);
        init_pairs(pairs.Get<uint64_t>());
    }
    auto b=banks.Get<uint8_t>();
    DataCopy(b, gp[first*bytes], bytes);
    for (int j=0; j<rounds; ++j) {
        const int base=(j%2)*bankBytes+32*(j/2), tile=first+j*step;
        pipe_barrier(PIPE_ALL);
        if (j+1<rounds) DataCopy(b[((j+1)%2)*bankBytes+32*((j+1)/2)], gp[(tile+step)*bytes], bytes);
        if constexpr (Decode) {
            for (int i=0; i<2; ++i)
                decode(halves.Get<half>()[(2*j+i)*16], b[base+i*bytes/2], idx.Get<int32_t>(),
                       pairs.Get<uint32_t>(), 8*k);
        }
    }
    pipe_barrier(PIPE_ALL);
    const int sink=*reinterpret_cast<volatile __gm__ int32_t*>(mode);
    if (sink==0) return;
    if constexpr (Decode) {
        auto h=halves.Get<uint8_t>();
        const int dst=first*rounds*64;
        if (sink==1) {
            for (int j=0; j<rounds; ++j) DataCopy(go[dst+64*j], h[64*j], 64);
        } else {
            DataCopy(go[dst], h, 64*rounds);
        }
    } else {
        const int dst=first*rounds*32;
        if (sink==1) {
            for (int j=0; j<rounds; ++j) {
                const int slot=(j%2)*(rounds/2)+j/2;
                DataCopy(go[dst+32*slot], b[(j%2)*bankBytes+32*(j/2)], 32);
            }
        } else {
            const DataCopyParams blocks{2, static_cast<uint16_t>(rounds/2), static_cast<uint16_t>(bytes/32), 0};
            DataCopy(go[dst], b, blocks);
        }
    }
    pipe_barrier(PIPE_ALL);
}

extern "C" __global__ __aicore__ void k2e_unpack(GM_ADDR p, GM_ADDR mode, GM_ADDR y, int32_t k, int32_t tiles) {
    k2e_probe<true>(p,mode,y,k,tiles);
}
extern "C" __global__ __aicore__ void k2e_copy(GM_ADDR p, GM_ADDR mode, GM_ADDR y, int32_t k, int32_t tiles) {
    k2e_probe<false>(p,mode,y,k,tiles);
}
