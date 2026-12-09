# W4A16 / Ascend310P3 (K2)

## Frozen contract

- Symmetric signed INT4, no zero point. Logical `W[N,K]`, row-major. Byte
  `packed[n,j]` contains two two's-complement codes in `[-8,7]`: low four
  bits for `k=2*j`, high four for `k=2*j+1`. No row padding.
- Group size **128** on K. One binary16 scale per group in contiguous
  `scales[N,K/128]`. `w32 = float32(code) * float32(scale)`. Only whole
  groups: host tiling rejects `K % 128 != 0` before launch, including K=1.
- `x[1,K]` binary16, products and reduction binary32. Result `[1,N]`
  binary16, one final `CAST_NONE` (RNE). No GM dequantized weight matrix.
- Single-row diagnostics share this layout: unpack emits exact binary16
  integer codes, dequant emits binary16 rounded weights, dot emits one
  binary16 result. A single *nonzero* code is valid in a full group.
- This spike accepts compact ND inputs, `K=128,2304,3072`; fused tiles are
  16 rows, `N=2304,3072,4096` (also N=16 for boundary tests). Single-row
  diagnostics accept N=1 only. No fallback or implicit padding of inputs.

## G0 protocol (set before measurement)

The independent CPU oracle decodes the actual serialized bytes. Report
max absolute error, relative L2, and relative error at `argmax(abs(ref))`
(zero reference: zero error for an exact match). Report both unrounded and
RNE binary16 references. Unpack and rounded dequant must be bit-exact.
For dot/GEMV require finite output, `rel_l2 <= 1e-3` to the rounded FP64
reference and pointwise `abs(err) <= 1e-3*abs(ref) + 2e-4` on the fixed
fixtures. Compare the FP64 quantized projection separately to the FP64
projection of the original FP16 weights. Each case must match byte-for-byte
over 20 consecutive calls; repeat with a second seed and fresh allocations.
