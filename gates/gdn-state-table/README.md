# GDN 状态表门禁

对象：310P `npu_recurrent_gated_delta_rule_310`，对应补丁 `0001-gdn-17856-state-table.patch`（上游 [PR #18730](https://github.com/vllm-project/vllm-ascend/pull/18730)）。

| 文件 | 作用 |
| --- | --- |
| `repro_gdn_17856.py` | 最小复现。两请求 `[2,4]`，k/v/beta=0、g=log(0.5)，状态每步减半，因此期望值由算术直接给出；A 的历史第 4 槽设为 0.5，排除"选错槽位碰巧通过"。 |
| `check_gdn_state_table_310.py` | 回归门禁：二维状态表、变长请求、eager 与 Graph 两条路径，检查输出**和全部状态槽**（不只看输出非零）。 |
| `run-gdn-state-table-check.sh` | 启动器。独立容器、`--network none`、只暴露指定 NPU，不影响在线服务；`--graph` 切换 Graph 路径，`GDN_WRAPPER_SOURCE` 注入实验 wrapper。 |

## 判据

- 每个状态槽与逐步 FP32 递推一致，容差按 dtype 固定；全部有限。
- 断言覆盖全部槽位，不接受"输出非零/接口不报错"作为通过。
- Graph 路径与 eager 路径分别记录，不互相替代。

已知限制：原始证据覆盖固定版本、单卡、已测几何；未纳入 padding、混合 batch、任意请求数量和状态别名。若改为 gather 历史状态，所有源状态须先 gather 再写，避免别名覆盖。
