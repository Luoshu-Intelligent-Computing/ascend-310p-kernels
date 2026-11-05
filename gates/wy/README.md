# WY 门禁

对象：PR17640（[vllm-ascend#17640](https://github.com/vllm-project/vllm-ascend/pull/17640)，head `18163f6b`）里的 `chunk_gated_delta_rule_compute_wy`。上下文见 `docs/` 与本仓 README 的补丁队列：WY 的误差来源在 βK 单次 FP16 舍入、g 的串行前缀和和一条经验性快速倍增准入。

| 文件 | 作用 |
| --- | --- |
| `wy_snapshot_reference.py` | 独立 CPU FP32 参考：按 64 token chunk 做三角求解，产出 q/k/w/u/g。不导入 NPU，不复用 Torch 行更新。 |
| `test_wy_snapshot_reference.py` | 参考自身测试：token 递推与行更新交叉验证、局部超差必须被拒。 |
| `patch_pr17640_wy_fp32.py` | 只改精度路径的补丁脚本。绑定上游 git blob `6b2f061f`，重复应用或源文件不符时拒绝执行。 |
| `check_pr17640_wy_patch.py` | CPU 侧集成检查：补丁可应用、应用后源码哈希符合预期。**不是数值门禁。** |
| `build_pr17640_wy_extension.py` | 从固定上游提取 WY 绑定到独立命名空间编译，用于在不替换整镜像的前提下单独测这个算子。 |
| `check_pr17640_wy_310.py` | 设备侧 G0：GVA 形状下的正确性 + 延迟，CPU 参考为 oracle。 |

## 判据

- q/k 必须精确；w/u/g 容差 `atol=5e-4, rtol=0.04`，relative RMSE ≤ 0.02，全部有限。
- 三次逐位重复一致；另加连续排队三次、统一读回按字节比较。
- 真实快照与最小触发组合都必须不劣于同轮 Torch 参考，且候选超差元素为 0。
- 平方误差以 1e-12 为底，避免小值放大。

历史结果（2026-11-05，CANN 9.2.1）：修复后原生 162/162，同轮 Torch 128/162；模型级 G1 因缺少同模型 BF16 参考未完成，**采用结论仍待定**，见 `ascend310p-llm` 的 `results/wy921-fix-20261105/`。
