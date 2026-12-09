# W4A16 G0

Use the isolated 310P3 die and the CANN 9.2.1 / torch 2.10.0+cpu /
torch_npu 2.10.0.post7 measurement image. Build **inside** that image.
From the repository root in the container, with the CANN environment sourced:

```bash
cmake -S ops/w4a16 -B /tmp/k2-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/k2-build -j4
for layer in unpack dequant dot gemv; do
    python3 -Bu gates/w4a16/check.py "$layer" /tmp/k2-build/libw4a16.so || exit 1
done
```

Use a fresh build directory. Each layer can also be run alone. On the
measurement host the **entire** container lifetime must be covered by the
die1 lock; map only that compute device and set `ASCEND_RT_VISIBLE_DEVICES=0`.
Tests, data layout and frozen tolerances: `ops/w4a16/`. JSON lines include
per-case errors before/after reference rounding, byte repeats and (where an
original weight exists) model quantization error. This spike is not registered
as a framework fallback or integrated with model inference.
