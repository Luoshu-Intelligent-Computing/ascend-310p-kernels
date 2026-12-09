#include "kernel_operator.h"
using namespace AscendC;
#include "decode.inc"

// Diagnostic-only fixed tile. Each block owns contiguous channels, never another core's L1.
extern "C" __global__ __aicore__ void c1b_probe(GM_ADDR x, GM_ADDR packed, GM_ADDR scales,
    GM_ADDR y, GM_ADDR parts, GM_ADDR codes, int32_t mode) {
    constexpr int K=2304, N=2304, G=18, W=2048, C=256;
    GlobalTensor<half> gx, gs, gy, gh;
    GlobalTensor<uint8_t> gp;
    GlobalTensor<float> gc;
    gx.SetGlobalBuffer((__gm__ half*)x); gp.SetGlobalBuffer((__gm__ uint8_t*)packed);
    gs.SetGlobalBuffer((__gm__ half*)scales); gy.SetGlobalBuffer((__gm__ half*)y);
    gc.SetGlobalBuffer((__gm__ float*)parts); gh.SetGlobalBuffer((__gm__ half*)codes);
    TPipe pipe;
    TBuf<TPosition::VECCALC> lut, packedBuf, dec, ix, positions, nz, s16, s32, scaleIx, weights, work, acc, out;
    TBuf<TPosition::A1> al; TBuf<TPosition::B1> bl;
    TBuf<TPosition::A2> aa; TBuf<TPosition::B2> bb;
    TBuf<TPosition::CO1> cc; TBuf<TPosition::CO2> cu;
    pipe.InitBuffer(lut,1024); pipe.InitBuffer(packedBuf,W/2); pipe.InitBuffer(dec,W*2);
    pipe.InitBuffer(ix,W*2); pipe.InitBuffer(positions,W*2); pipe.InitBuffer(nz,W*2);
    pipe.InitBuffer(s16,16*G*2); pipe.InitBuffer(s32,16*G*4); pipe.InitBuffer(scaleIx,G*64);
    pipe.InitBuffer(weights,64); pipe.InitBuffer(work,C*4); pipe.InitBuffer(acc,2*C*4); pipe.InitBuffer(out,C*2);
    pipe.InitBuffer(al,16*K*2); pipe.InitBuffer(bl,2*W*2); pipe.InitBuffer(aa,W*2);
    pipe.InitBuffer(bb,W*2); pipe.InitBuffer(cc,C*4); pipe.InitBuffer(cu,C*4);
    auto b=packedBuf.Get<uint8_t>(); auto d=dec.Get<half>(); auto z=nz.Get<half>();
    auto perm=positions.Get<uint32_t>(); auto si=scaleIx.Get<uint32_t>();
    auto a1=al.Get<half>(); auto b1=bl.Get<half>(); auto a2=aa.Get<half>(); auto b2=bb.Get<half>();
    auto c1=cc.Get<float>(); auto c=cu.Get<float>(); auto w=weights.Get<float>(); auto u=work.Get<float>();
    auto sum=acc.Get<float>(); auto oh=out.Get<half>(); auto sf=s32.Get<float>();
    init_pairs(lut.Get<uint64_t>());
    for (int i=0;i<W/2;++i) perm.SetValue(i,4*((i/8%16)*64+(i/128)*8+i%8));
    for (int g=0;g<G;++g) for (int i=0;i<16;++i) si.SetValue(g*16+i,4*(i*G+g));
    for (int k=0;k<K;k+=16) DataCopy(a1[k*16],gx[k],{16,1,K/16-1,0});
    pipe_barrier(PIPE_ALL);
    LoadData2DParams lp; lp.repeatTimes=8; lp.srcStride=1; lp.ifTranspose=false;
    MmadParams mp; mp.m=16; mp.n=16; mp.k=128; mp.cmatrixInitVal=true;
    DataCopyEnhancedParams ep; ep.blockMode=BlockMode::BLOCK_MODE_MATRIX;
    // Modes 1..6 repeat ONLY the selected stage four extra times (paired with 0).
    // 7 interleaves next decode with pending Mmad. 8 emits full correctness witnesses.
    for (int nt=0;nt<18;++nt) {
        int n=(GetBlockIdx()*18+nt)*16;
        DataCopy(s16.Get<half>(),gs[n*G],16*G);
        pipe_barrier(PIPE_ALL);
        Cast(sf,s16.Get<half>(),RoundMode::CAST_NONE,16*G);
        Duplicate(sum,0.0f,C);
        pipe_barrier(PIPE_ALL);
        for (int g=0;g<G;++g) {
            // Prefetch the next packed tile before issuing the current Mmad. Decode uses only PIPE_V.
            if (mode!=7 || g==0) {
                DataCopy(b,gp[n*(K/2)+g*64],{16,2,K/64-2,0});
                pipe_barrier(PIPE_ALL);
                for(int r=0;r<(mode==1?5:1);++r) decode(d,b,ix.Get<int32_t>(),lut.Get<uint32_t>(),W);
            }
            for(int r=0;r<(mode==2?5:1);++r) {
                Gather(z.ReinterpretCast<uint32_t>(),d.ReinterpretCast<uint32_t>(),perm,0,W/2);
                pipe_barrier(PIPE_V);
            }
            pipe_barrier(PIPE_ALL);
            if(mode==8) DataCopy(gh[(n/16*G+g)*W],z,W);
            auto resident=b1[(g%2)*W];
            for(int r=0;r<(mode==3?5:1);++r) { DataCopy(resident,z,W); pipe_barrier(PIPE_ALL); }
            if(mode==7 && g+1<G) {
                DataCopy(b,gp[n*(K/2)+(g+1)*64],{16,2,K/64-2,0});
                pipe_barrier(PIPE_ALL);
            }
            for(int r=0;r<(mode==4?5:1);++r) {
                LoadData(a2,a1[g*W],lp); LoadData(b2,resident,lp);
                pipe_barrier(PIPE_ALL);
                Mmad(c1,a2,b2,mp);
                if(mode==7 && g+1<G) decode(d,b,ix.Get<int32_t>(),lut.Get<uint32_t>(),W);
                pipe_barrier(PIPE_ALL);
            }
            for(int r=0;r<(mode==5?5:1);++r) { DataCopy(c,c1,{1,1,0,0},ep); pipe_barrier(PIPE_ALL); }
            if(mode==8) DataCopy(gc[(n/16*G+g)*C],c,C);
            // Keep the group sum unchanged through the redundant repetitions.
            auto prev=sum[(g%2)*C]; auto next=sum[((g+1)%2)*C];
            for(int r=0;r<(mode==6?5:1);++r) {
                Gather(w,sf,si[g*16],0,16); pipe_barrier(PIPE_V);
                for(int m=0;m<16;++m) Mul(u[m*16],c[m*16],w,16);
                pipe_barrier(PIPE_V);
                Add(next,prev,u,C); pipe_barrier(PIPE_V);
                if(g==G-1) {
                    Cast(oh,next,RoundMode::CAST_NONE,C); pipe_barrier(PIPE_ALL);
                    DataCopy(gy[n],oh,{16,1,0,N/16-1}); pipe_barrier(PIPE_ALL);
                }
            }
            pipe_barrier(PIPE_ALL);
        }
    }
}
