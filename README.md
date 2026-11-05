# ascend-310p-kernels

Atlas 300I Duo（Ascend 310P3）上的算子、融合实现，以及针对 [vLLM-Ascend](https://github.com/vllm-project/vllm-ascend) 和 CANN 的补丁队列。本仓库承载所有模型（LLM / ASR / OCR / Embedding / Rerank）共用的底层改动，模型接入方式不在这里。

> 本项目不是华为、vLLM 官方发布。

## 为什么存在

310P 在 vLLM-Ascend 上游的维护强度低于 910B/910C，部分模型路径长期停在"能跑但没有数值门禁"的状态。我们在这批芯片上做持续适配，遇到的问题和修复需要有一个统一、可复现、可回上游的位置，而不是散落在各次实验的临时目录里。

## 内容划分

| 目录 | 内容 |
| --- | --- |
| `patches/<upstream>/` | 针对固定上游提交的补丁，按上游文件路径组织 |
| `ops/` | 我们自有的 AscendC / 融合算子实现与独立测试 |
| `gates/` | 算子级门禁：CPU FP32 参考、逐位重复、触发输入回归集 |
| `build/` | 与上游提交绑定的构建入口 |
| `docs/` | 补丁来源说明、判据定义、历史结论迁移 |

## 补丁队列格式

`patches/<upstream>/<序>-<slug>.patch`，每个补丁在 `patches/<upstream>/README.md` 中一行说明：

```
- <文件>：来源 <取证依据>；上游 PR/issue <链接 或 无>；状态 <open/merged/无上游>；为什么需要 <一句话>
```

规则：

- 上游已合并的补丁从队列中删除，不是重复应用。
- 通用问题优先等上游修复，不在本地长期打补丁。
- 补丁只含最小改动；配套测试随补丁一起提交。
- 适合回上游的修复，在 `docs/upstream/` 留提交模板和复现材料。

## 门禁

每个算子改动必须通过：

1. **G0 算子**：对 CPU FP32 参考的容差检查 + 逐位重复一致；
2. **触发集**：该算子历史上出过偏差的输入组合，固定为回归用例；
3. 改动涉及数值路径时，模型级 G1/G2 由模型适配仓负责。

未通过门禁的候选默认关闭，只进 `docs/` 记录。

## 来源与许可

- 补丁针对上游代码，遵循上游各自的许可证（vLLM-Ascend: Apache-2.0）。
- 本仓自有代码：Apache-2.0，见 [LICENSE](LICENSE)。
- 历史实验材料见 [docs/migration-310p-vllm-ascend.md](docs/migration-310p-vllm-ascend.md)。

## 相关仓库

| 仓库 | 职责 |
| --- | --- |
| `ascend-310p-kernels`（本仓，公开） | 算子、补丁队列、算子门禁 |
| `ascend-310p-models`（模型适配） | 各模型接入配置、启动参数、G1/G2 判定 |
| `ascend-lab`（私有） | 上游版本固定、预研实验、未定型报告 |
