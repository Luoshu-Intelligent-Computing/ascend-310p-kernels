// Host-only control-flow trace. No numerical emulation or production include path.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <type_traits>

#define __aicore__
#define __global__
#define __gm__
using GM_ADDR = void*;
namespace AscendC {
using half = _Float16;
inline std::map<std::string, long> calls, lanes;
inline void issue(const char* name, int n) { ++calls[name]; lanes[name] += n; }
inline int block;
inline int GetBlockIdx() { return block; }
inline int GetBlockNum() { return 8; }
enum Pipe { PIPE_ALL, PIPE_V };
inline void pipe_barrier(Pipe p) { issue(p == PIPE_ALL ? "ALL" : "V", 0); }
enum class RoundMode { CAST_NONE, CAST_RINT };
enum class TPosition { VECCALC };
struct BinaryRepeatParams { int params[6]; };
template<class T> struct LocalTensor {
    template<class U> LocalTensor<U> ReinterpretCast() { return {}; }
    LocalTensor operator[](int) { return {}; }
    void SetValue(int, T) { if constexpr (std::is_same_v<T,uint64_t>) issue("lut_store64",1); }
};
template<class T> struct GlobalTensor {
    void SetGlobalBuffer(T*) {}
    GlobalTensor operator[](int) { return {}; }
    T GetValue(int) { return T(0); }
};
template<TPosition> struct TBuf { template<class T> LocalTensor<T> Get() { return {}; } };
struct TPipe { template<class T> void InitBuffer(T&, int) {} };
template<class T> void DataCopy(LocalTensor<T>, GlobalTensor<T>, int n) { issue("read",n*sizeof(T)); }
template<class T> void DataCopy(GlobalTensor<T>, LocalTensor<T>, int n) { issue("write",n*sizeof(T)); }
template<class T,class U> void Cast(LocalTensor<T>,LocalTensor<U>,RoundMode,int n) { issue("Cast",n); }
template<class T,class U> void Gather(LocalTensor<T>,LocalTensor<T>,LocalTensor<U>,int,int n) {
    issue(std::is_same_v<T,float> ? "pad_gather" : "pair_gather",n);
}
template<class T> void MulAddDst(LocalTensor<float>,LocalTensor<T>,LocalTensor<T>,int m,int r,BinaryRepeatParams) {
    issue("VMLA",m*r);
}
template<class T> void WholeReduceSum(T,T,int m,int r,int,int,int) { issue("reduce",m*r); }
#define Add(a,b,c,n) issue("Add",n)
#define Adds(a,b,c,n) issue("Adds",n)
#define Mul(a,b,c,n) issue("Mul",n)
#define Muls(a,b,c,n) issue("Muls",n)
#define Duplicate(a,b,n) issue("Duplicate",n)
}
