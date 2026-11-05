# chunk_fwd_o 门禁

对象：`csrc/moe/chunk_fwd_o_vllm` 的 arch20 GDN prefill kernel，对应补丁 `0002-gdn-causal-mask-vector.patch`。

| 文件 | 作用 |
| --- | --- |
| `qwen38_chunk_causal_probe.py` | 精确掩码探针。q/k 共用单位坐标、V 为单位基、H=0、g=0，前 64 个输出列必须精确等于 `tril(ones(64,64))`。不经过 GDN/WY，直接暴露 `chunk_fwd_o` 的掩码。 |
| `qwen38_gdn_tp2_probe.py` | TP2 组件门禁：对独立 CPU 递推比较 GDN 几何，`--tokens 512` 覆盖 64-token epilogue 之外的路由。 |
| `qwen38_chunk_kernel_bench.py` | 单 kernel 计时（warmup + 设备事件），只用于观察补丁是否引入回退，**不能**推导整模 prefill 提升。 |

## 判据

- 掩码：64 token 时输出必须逐元素精确匹配 `tril`，不是容差比较。
- TP2：与 CPU 递推比较，固定几何 H=8/HV=24/D=128，512 token 补充门禁。
- 计时：只报单 kernel 中位延迟和比值；不同候选之间必须同轮、同镜像、同几何。
