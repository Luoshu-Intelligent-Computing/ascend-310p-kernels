# 从 310p-vllm-ascend 迁移的历史材料

原仓库 `Luoshu-Intelligent-Computing/310p-vllm-ascend`（2026-07，已归档）记录了 Qwen3.6-35B-A3B-w8a8 在 310P 上的长上下文方案。逐文件对照上游后，结论如下。

## 已被上游取代，不再移植

| 原实现 | 现状 |
| --- | --- |
| `poc/src/attention_mask.py` 的 128K 动态掩码 | 上游改为固定压缩掩码（`COMPRESSED_MASK_SEQ_LEN=2048`），常规路径不再分配 `max_seqlen²` |
| `poc/src/metadata_builder.py`、`poc/src/attention_v1.py` | 上游接口已多次变更，原文件与新签名不兼容 |
| `get_attention_mask` 返回 `None` 以跳过预分配 | 上游已有条件地压到 2048 |

## 仍有价值，待评估后决定是否成补丁

1. **压缩掩码不可用路径下的内存**：`is_compressed_mask_supported()` 为 false 时，`get_splitfuse_mask` 仍从 `[max_seqlen, max_seqlen]` 取整张掩码；`max_model_len=131072` 时为 34 GB。原 `nightly` 版本改为按 token 即时生成 `[T, max_seqlen]`（T ≤ 1024），峰值约 256 MB。是否成补丁取决于该路径在 310P 生产参数下是否可达。
2. **掩码缓存作用域**：上游 `causal_attn_mask_cache` / `non_causal_attn_mask_cache` 仍是实例变量，每层各一份；类变量可去重。压缩掩码下每份约 8 MB，影响有界。

## 保留的历史结论（原文见原仓库）

- POC 基线（CANN 9.0.T3）：128K 上下文、`max_num_batched_tokens=1024` 上限、GSM8K 98.0%、GPQA-Diamond 80.0%（20 样本）。
- nightly（CANN 9.1.0-beta.1）相对 POC 的 Prefill 提升 11–53%、Decode +8~12%。
- 约束：310P 上 `max_num_batched_tokens` 不得超过 1024（ATB 算子精度限制）。

这些结论未在本仓重新验证，不带门禁状态。
