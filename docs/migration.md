# 证据迁移（来自 `ascend310p-llm` 与 `310p-vllm-ascend`）

本仓只放**可复用**的补丁、门禁和判据。一次性实验、站点运行记录、模型权重、镜像内容留在原仓或运行环境，不迁入。

## 从 `ascend310p-llm` 迁入的内容

| 原路径 | 现路径 | 说明 |
| --- | --- | --- |
| `patches/qwen36/gdn-17856-state-table.patch` | `patches/vllm-ascend/0001-gdn-17856-state-table.patch` | 内容不变，只改命名 |
| `patches/qwen38/gdn-causal-mask-vector.patch` | `patches/vllm-ascend/0002-gdn-causal-mask-vector.patch` | 内容不变 |
| `patches/qwen38/compact-single-request-budget.patch` | `patches/vllm-ascend/0003-compact-single-request-budget.patch` | 内容不变 |
| `patches/qwen38/hccl-buffer-experiment.patch` | `patches/vllm-ascend/0004-hccl-buffer-experiment.patch` | 内容不变 |
| `results/wy921-fix-20261105/pr17640-wy-fp32.patch` | `patches/vllm-ascend/pr17640/0001-wy-kernel-fp32.patch` | 内容不变 |
| `tools/wy_snapshot_reference.py` 及测试 | `gates/wy/` | CPU FP32 参考与自检 |
| `tools/patch_pr17640_wy_fp32.py`、`check_pr17640_wy_patch.py` | `gates/wy/` | 绑定上游 blob 的补丁脚本与 CPU 集成检查 |
| `tools/build_pr17640_wy_extension.py`、`check_pr17640_wy_310.py` | `gates/wy/` | 独立扩展构建与设备侧 G0 |
| `tools/check_gdn_state_table_310.py`、`repro_gdn_17856.py`、`run-gdn-state-table-check.sh` | `gates/gdn-state-table/` | 启动器改为从自身目录挂载，不再假设 `tools/` |
| `tools/qwen38_chunk_causal_probe.py`、`qwen38_gdn_tp2_probe.py`、`qwen38_chunk_kernel_bench.py` | `gates/chunk-fwd-o/` | 内容不变 |

`ascend310p-llm` 里的原路径保留（该仓继续承载实验记录），本仓是唯一维护副本；后续修改只在本仓进行，原仓引用指向本仓。

**未迁入**：`benchmarks/ascend310p/` 下的性能与诊断脚本、`experimental/`、`results/`、`deploy/`、`runtime/`。这些绑定具体运行环境与样本，不属于算子层的可复用资产。`benchmarks/ascend310p/build_pr17640_wy_extension.py` 与 `tools/` 版本内容不同（前者带实验参数），以本仓 `gates/wy/` 版本为门禁入口。

## 从 `310p-vllm-ascend` 迁入的内容

见 [migration-310p-vllm-ascend.md](migration-310p-vllm-ascend.md)：原仓代码与当前上游对照后无直接复用价值，只保留两条待评估思路，以及一组不带门禁状态的历史数字。

## 待处理

- 128K 压缩掩码不可用路径的分配上限（`max_seqlen²`）。需要先在当前上游上确认是否仍存在，再决定补丁或上游 issue。
- `0004-hccl-buffer-experiment.patch` 只是实验开关，评估后应删除或转成上游可接受的配置项。
