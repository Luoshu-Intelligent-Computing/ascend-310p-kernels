# K3：310P3 SDK 核实，2026-12-09

目标为 `ychy-a2` 上 `quay.io/ascend/vllm-ascend@sha256:e0e9b3bee1b50fec0b2dec802fa458b1ce0cc428521a41007735d1b85b3732c4`，CANN 9.2.1。以下路径前缀 `X=/usr/local/Ascend/cann-9.2.1/x86_64-linux`，`B=$X/asc/impl/basic_api`。`I` 指 `$B/kernel_operator_data_copy_intf_impl.h`，`D` 指 `$B/dav_m200/kernel_operator_data_copy_impl.h`。**未运行任何搬运探针**。

## 通路

| 通路 | SDK 源码 | 编译验证：目标文件中对应的指令 | 设备实测 |
|---|---|---|---|
| UB→L1，普通 DataCopy | `I:348–395,1041–1069` 按物理位置分派；`D:114–127` 为 MTE3 `copy_ubuf_to_cbuf` | FP16 三种 UB 位置 × A1/B1 六种组合均生成 `MOV_UB_TO_L1`；count 与块参数均通过 | 待核 |
| UB→L1，DataCopyPad | `I:1485–1503,1685–1703` 有四参数 local/local ND2NZ 外壳；`D:1386–1400` 仅三参数不支持桩。普通 DataCopy 的 ND2NZ 也不是基本搬运，见 `D:146–150` | FP16 两种 Pad 参数均失败：`I:1501:5` / `I:1701:5`，首错同为 `error: no matching function for call to 'DataCopyPadUB2L1Impl'` | 待核 |
| UB→L0A/L0B | `I:367–391` 无分支；`$B/kernel_operator_mm_load2d_impl.h:42–55` 将 local 源解释为 `__cbuf__`，不是 UB | 两目标的 DataCopy 均 rc=0，无请求的搬运；LoadData 也均 rc=0，但生成 `LOAD_L1_TO_L0{A,B}_2D.f16`，从 L1 读同一数值地址 | 待核 |
| A1→A2 / B1→B2 | 同上 LoadData 2D，`$B/dav_m200/kernel_operator_mm_impl.h:43–94`，`load_cbuf_to_ca/cb` | 各自生成上述 L1 load | 待核 |
| A1/B1→VECIN | `I:392–395`、`D:131–143,1415–1419`，MTE1 `copy_cbuf_to_ubuf` | 均为 `MOV_L1_TO_UB` | 待核 |
| CO2→VECIN；CO2→GM | `$B/kernel_event.h:381–401,433–440`：2002 上 CO2=UB；`I:294–305,367–375`、`D:79–110` | 分别 `MOV_UB_TO_UB`、`MOV_UB_TO_OUT`。CO2 不限于 GM | 待核 |
| CO1→CO2 / CO1→VECIN | CO1=L0C；`I:1083–1092` enhanced，`D:1221–1224,509–529`，矩阵模式 FP32；按物理 UB 分派 | 均为 `MOV_L0C32_TO_UB`，不是前一行的 UB→UB | 待核 |
| 独立 Vector Core，UB→L1 | `D:117–119` 的 `__DAV_M200_VEC__` 分支明确不支持 | `dav-m200-vec` FP16 rc=0，无 `MOV_UB_TO_L1` | 待核 |

**SDK 源码（dtype 与长度）**：`$X/data/platform_config/Ascend310P3.ini:208` 的 `Intrinsic_data_move_ub2l1` 只列 i8/u8、i16/u16、i32/u32、FP16、FP32。`I:355–379` 在 2002 无该 dtype 白名单，`D:124–126` 用 `void*` 搬块，不做数值转换。平台清单、C++ 模板接受集合、硬件算术类型不是一个概念。

**编译验证**：VECIN→A1 的 `int8_t/uint8_t/int16_t/uint16_t/int32_t/uint32_t/int64_t/uint64_t/half/float/double/bfloat16_t` 全部生成相同的 `MOV_UB_TO_L1`。bf16 是原生 SDK 名称，没有用 uint16 别名或替代实现。这证明能生成按块搬运，不证明 bf16 数值运算或端到端正确性。

**SDK 源码（普通 UB↔L1）**：`I:820–854` 的 `count` 按元素计；`count*sizeof(T)` 应为 32 B 整倍数，不足一个块的尾部按整数除法舍去，不补齐。`DataCopyParams` 的 `blockCount` 是 burst 数（1..4095），`blockLen` 是每个 burst 的 32 B 块数（1..65535）；两个 stride 是相邻 burst 间的额外 32 B 块数，不是字节。最小一次 32 B。见 `D:31–36,120–126,136–142` 以及 `$B/utils/kernel_check_data_copy_util.h:322–347,380–388`。两端均用 32 B 对齐的 LocalTensor 起址（CPU debug 构造检查 `$B/kernel_tensor_impl.h:772–791`）；m200 搬运函数自身只显式断言 UB 端，未通过试错确定硬件的未对齐行为。不能把普通块单位套给 LoadData 或 L0C 矩阵搬运。

**官方文档**：CANN 8.5.0 commercial《基础数据搬运》`atlasascendc_api_07_0103.html` 表 5（Local→Local）的 Atlas 推理 AI Core 行为上述 11 型，不含 bf16；`CO2→GM` 在**表 6**（UB→GM），不是表 5 的排他性约束。表 5 不是 LoadData 或 enhanced DataCopy 的接口清单；未列不能推出硬件不通。官方页面：`https://www.hiascend.com/doc_center/source/zh/canncommercial/850/API/ascendcopapi/atlasascendc_api_07_0103.html`。

## 复核

`compile.tsv` 是独立编译的原始结果，每行一个 kernel。用上面的 digest 在 ychy-a2 启动无设备/无驱动挂载的容器，把本目录只读挂到 `/probe`；镜像内执行：

```bash
source /usr/local/Ascend/cann-9.2.1/set_env.sh
python3 /probe/compile.py
cd /usr/local/Ascend/cann-9.2.1/x86_64-linux
g++ -std=c++17 -Iinclude /probe/capacity.cpp -Llib64 -ltiling_api -lplatform -lgraph_base -lc_sec -lunified_dlog -o /tmp/capacity
/tmp/capacity
```

`compile.py` 记录 bisheng 返回码及首条错误；成功时列出反汇编中的搬运助记符。公共 `MOV_OUT_TO_UB` 是 kernel 入口参数装载，不算通路。早期宏名与 SDK 枚举冲突且 include 路径不全的编译不计入结果。`capacity.cpp` 是离线主机 SDK 接口，不是设备测量。

设备侧在 ychy-a2 的新空 run 目录放 `device.py`、`die1.sh`，执行 `bash die1.sh`。只查 ACL 和用内置 MatMul、Add 采 CSV，不加载探针。原始产物：`ychy-a2:~/ascend-lowbit/runs/K3-20261209-SDK/{device.log,<组名>/*/PROF_*/mindstudio_profiler_output/op_summary*.csv}`；查询返回值、表头差异及可解释范围见 ascend-lab 的 `docs/hardware/310p-capability-matrix.md`。未 reset、未安装包。
