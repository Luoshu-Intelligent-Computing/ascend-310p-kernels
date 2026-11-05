# patches/vllm-ascend

针对固定上游提交的 vllm-ascend 补丁。每个补丁只能用 `git apply` / `patch -p1` 应用到它标明的基线上，**不同基线的补丁不能串成一条 series**：0001 属于 0.23 生产线，0002–0004 属于 Qwen3.8 TP2 实验线（opensensor fork）。

| 文件 | 基线 | 改动 | 上游状态 | 为什么需要 |
| --- | --- | --- | --- | --- |
| `0001-gdn-17856-state-table.patch` | vllm-ascend main `bc8115ed7fdc7e500320b5de70742ef049b4c1a2` | Python wrapper `vllm_ascend/_310p/ops/fla/gdn_310.py`、host tiling、kernel、tiling 数据结构（4 文件） | [PR #18730](https://github.com/vllm-project/vllm-ascend/pull/18730) OPEN，head `50fbb5a9`（2026-10-14） | 上一轮接受数大于当前 query 长度时，历史状态必须从上一轮完整请求行读取；旧实现按当前压紧槽位定位，状态不更新，输出缓冲还会复用旧值 |
| `0002-gdn-causal-mask-vector.patch` | opensensor/vllm-ascend `ffa980c1d0ac9f31cd1dbbd06cd4bd3286571032` | `csrc/moe/chunk_fwd_o_vllm` arch20 gemm kernel + epilogue qkmask（2 文件） | 无上游（未向 opensensor fork 或 vLLM 提交） | `chunk_fwd_o` 的 `InitCausalMask()` 与 64-token epilogue 各自生成掩码，只改前者不够；T≥64 时 token 56 输出越界 |
| `0003-compact-single-request-budget.patch` | 同上 | `vllm_ascend/worker/worker.py` | 无上游 | 单请求 compact live-state 分支没有把物理 KV 换算进 planner 预算：3968 输入不调度 |
| `0004-hccl-buffer-experiment.patch` | 同上 | `vllm_ascend/utils.py` | 无上游 | 仅为规避权重装载后 profile OOM 的实验开关（`QWEN38_HCCL_BUFFER_MIB`），默认值保持不变；不属于正确性修复，是否长期保留待定 |

## PR17640 子队列

`patches/vllm-ascend/pr17640/` 针对 [PR #17640](https://github.com/vllm-project/vllm-ascend/pull/17640) 的 head `18163f6b1d208ab3b4fb06e9752225611c37f40e`（2026-11-05，OPEN），基线是 PR 本身而不是 main，因此单列。

| 文件 | 改动 | 上游状态 | 为什么需要 |
| --- | --- | --- | --- |
| `pr17640/0001-wy-kernel-fp32.patch` | `csrc/moe/chunk_gated_delta_rule_compute_wy/op_kernel/arch20/compute_wy_kernel.h` 单文件 | 待提交/PR17640 讨论中 | βK 进 Gram Cube 前单次 FP16 舍入扰动三角系统；g 串行前缀和改补偿求和；去掉经验性 Frobenius 快速倍增准入。G0 162/162（同轮 Torch 128/162），模型级 G1 尚无同模型 BF16 参考，采用结论待定 |

`0001` 等价于 `gates/wy/patch_pr17640_wy_fp32.py` 的输出，两者必须一致；改一个就改另一个。

## 应用顺序

应用顺序：0.23 生产线上只用 0001；Qwen3.8 实验线按 0002 → 0003 → 0004，且 0004 只在需要压通信缓冲时加。补丁已应用过的源码不要重复应用。

## 维护规则

- 上游合并后删除对应补丁，不做本地长期维护。
- 0001 的目标是 PR #18730 合并；合并前本地保留，合并后从队列移除。
- 0002/0003 没有上游出口，改动最小化，配套门禁在 [`gates/chunk-fwd-o`](../../gates/chunk-fwd-o/)。

## 证据

- 0001：`ascend310p-llm` 的 [GDN 状态行修复记录](https://github.com/ychy7001/ascend310p-llm/blob/experiment/hyperqwen-310p-20261103/docs/qwen36/gdn-bug-fix.md) 与 [最小复现](https://github.com/ychy7001/ascend310p-llm/blob/experiment/hyperqwen-310p-20261103/docs/qwen36/gdn-17856-reproduction.md)。
- 0002–0004：[Qwen3.8 TP2 因果掩码定位](https://github.com/ychy7001/ascend310p-llm/blob/experiment/hyperqwen-310p-20261103/docs/qwen38/gdn-causal-mask-bug.md) 与 [bring-up 记录](https://github.com/ychy7001/ascend310p-llm/blob/experiment/hyperqwen-310p-20261103/docs/qwen38/bring-up.md)。
