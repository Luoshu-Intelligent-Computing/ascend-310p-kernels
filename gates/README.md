# gates

算子级门禁（G0）：对独立 CPU FP32 参考的容差检查、逐位重复一致、历史触发输入的固定回归集。所有条目都是"在固定镜像、固定 CANN、固定几何上可重跑"的检查，不是一次性实验脚本。

| 目录 | 覆盖对象 | 入口 | 是否需要 NPU |
| --- | --- | --- | --- |
| `wy/` | PR17640 的 `chunk_gated_delta_rule_compute_wy`（βK Gram 舍入、g 前缀和、额外准入分支） | `check_pr17640_wy_patch.py`（CPU）、`check_pr17640_wy_310.py`（NPU） | 两者各自需要 |
| `gdn-state-table/` | 310P `recurrent_gated_delta_rule_310` 的二维状态表、变长请求、Graph | `run-gdn-state-table-check.sh` | 是 |
| `chunk-fwd-o/` | `chunk_fwd_o` 的 64×64 因果掩码与 kernel 计时 | `qwen38_chunk_causal_probe.py` / `qwen38_gdn_tp2_probe.py` | 是（TP2） |

## 判据通用约定

- **参考实现独立**：参考必须是纯 FP32 的 CPU 实现，且不复用被测代码的中间结果。WY 的参考用三角求解，不复用 Torch 行更新；GDN 状态表用逐步递推。
- **逐位重复**：同一输入连续执行 3 次，输出按字节比较。要求全部分配零误差的用例不得只报容差。
- **触发集固定**：历史上出过偏差的输入组合（相关 k、弱衰减 g、v×1/2、g×0.25/0.0625、长 T）作为常驻回归，不随新发现漂移。
- **失败即关闭**：候选未过 G0 默认关闭，只进记录，不提供回退路径掩盖。
- **模型级不在本仓**：G1/G2（logprob 对照、任务集）属于模型适配仓，算子门禁不替代它们。

## 运行

多数条目依赖 310P 设备与 CANN 运行时，统一在容器内运行、不占用在线服务。CPU 部分可直接跑：

```bash
cd gates/wy
PYTHONPATH=. python3 -m unittest test_wy_snapshot_reference.py
python3 check_pr17640_wy_patch.py --source-root <pinned vllm-ascend checkout>
```
