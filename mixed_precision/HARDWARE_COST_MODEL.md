# ResNet-8 在 MAGIA 上的硬件代价模型（Phase 4：延迟查找表）

2026-11-30 · 代码 [profiling/cycle_model.py](profiling/cycle_model.py)、[hw_cost/](hw_cost/) · 结果 [results/latency_lut.csv](results/latency_lut.csv)、[results/hw_cost/](results/hw_cost/)

## 结论

1. **RedMulE 的 GEMM 只占 FP16 卷积时间的 7 %。** 实测（GVSoC）：64 % 是 Spatz 上的 im2col/打包，22 % 是 CV32 的 bias 广播循环，真正的 DMA 只占 3.5 %。只让乘法器更快，整网最多快 **1.066×**（GEMM 只占整网的 6.2 %）。
2. **如果激活仍以 FP16 存放、在 Spatz 上转换格式（drop-in），所有低精度格式都比 FP16 更慢**（整网 0.89–0.95×）：对 im2col 结果做转换的开销，比 GEMM 省下的周期还多。
3. **激活以低精度存放时**（由产生它的节点顺带量化），整网为 1.06–1.15×。INT8（W8A8）最快，1.15×：RedMulE 补丁让 GEMM 快 2 倍，抵过了反量化的开销。FP8 为 1.12×。INT4 只有 1.08×，因为 Spatz 要为 4 位激活多做一次打包。
4. **去掉 bias 广播循环这一个与精度无关的 kernel 修改，单独就有 1.25×**，比任何精度变化都大；与 INT8 激活叠加可到 1.48×。
5. **对之前 INT8 估计的修正**（`jack_redmule_hw/estimate/int8_estimate.py` 及相关文档已同步更新）：旧估算把 node profile 中整个 "DMA in" 当作 DMA 并减半（保守情形 1.13×），实测其中 87 % 是 CV32 的 bias 广播，真正的 DMA 字节减半只有 1.014×。它还假设 INT8 与 FP16 同为 64 MAC/周期，而 RedMulE 补丁实际是 128。
6. **按周期选精度，结果几乎就是全 INT8。** 按周期最优的策略（INT8，只有两个 1×1 捷径用 FP8）整网 1.147×、test 不掉点，只比全 INT8（1.146×）快 0.1 %。按 BitOPs 最优的 W8A4 策略反而更慢（1.125× 和 1.066×），因为 4 位激活要在 Spatz 上打包。在这样的代价结构下，HAQ 的位宽搜索找不到可行的更优策略（第 7 节）。

## 1. 哪些是实测，哪些是模型

| 内容 | 来源 |
|---|---|
| FP16 每个卷积的全部阶段及子阶段 | **GVSoC 实测**：基线 profile、两次加了打点的运行、RedMulE trace |
| FP8 的 GEMM 周期 | **GVSoC 的计时规则**（`light_redmule_v2.cpp` 的 `get_redmule_array_runtime()`），没有实际运行：SDK 目前只能提交 FP16 任务 |
| INT8 / W8A4 / W4A8 / INT4 的 GEMM 周期 | **按 RedMulE 补丁的设计推算**：`jack_redmule_hw/mixed/redmule-mixed.patch` 把每个 16 位 FMA 操作数字读成 2 个 INT8 或 4 个 INT4（W8A8 128、W4A4 256 MAC/周期）。补丁没有 W8A4 / W4A8 模式，这两种按 W8A8 模式计。GVSoC 里还没有整数 GEMM，没有实测 |
| 转换、拆半字节、反量化的开销 | **由实测推算**：Spatz 逐元素运算 0.48 周期/元素（bias 加法的实测斜率） |
| 其他部分随精度的变化 | **模型**：按实测部分中会随元素宽度变化的那一份缩放（第 4 节） |

FP16 时模型严格等于实测值（脚本中有断言），所有假设都是可以修改的参数。

## 2. 测量方法

原有的 node profile 只把每个卷积分成 alloc / data in / compute / data out / sync。我在一次性克隆的固定版本 SDK 里（SDK `20bb60c2`、GVSoC `b64a8405`、allconv 补丁、官方输入，与 `resnet8_redmule/run_variant.sh` 相同；原 SDK 不变），用 `perf_get_cycles()` 在 kernel 内部加了打点，在 GVSoC 上运行了两次：

- **第 1 次**：把 compute 阶段拆成 Spatz im2col/打包、GEMM（初始化 + 提交 + RedMulE + 等待）、Spatz bias 加法；
- **第 2 次**：再把 data-in 阶段拆成 X 的 DMA、W 的 DMA、CV32 的 bias 广播循环。

两次运行都通过了 SDK 的 golden 检查（0 mismatches），每次 36 行打点（9 个卷积 × 4 个 tile）。两次之间同一子阶段最多相差 3.5 %（打包）和 1.7 %（GEMM 步骤）：第 2 次在 data-in 中多了一次打印，四个 tile 的相对时序因此略有变化。这就是测量的重复性。

- compute 子阶段采用第 1 次的数据，data-in 子阶段采用第 2 次的数据。
- 每个卷积取基线 profile 中最慢的 tile。基线阶段减去打点部分后的余量单独记为 residual，各部分之和正好等于基线的 node 周期。
- 各阶段之和正好等于 node 周期，说明现在的 kernel **串行执行**：DMA 与计算没有重叠，T_layer 就是各部分之和。四个 tile 并行，每个节点取最慢的 tile，同步只占约 1 %。

## 3. FP16 实测拆分

![FP16 breakdown](results/hw_cost/fp16_breakdown.png)

| 部分 | 九个卷积合计（周期） | 占比 | 规律（九层拟合） |
|---|---:|---:|---|
| Spatz im2col / 打包 | 464,764 | 63.7 % | ≈ 2,858 + K ×（170 + 1.25 N），误差 ≤ 11 % |
| CV32 bias 广播 | 158,891 | 21.8 % | ≈ 1,692 + 6.7 M·N（每元素一次标量存储），误差 ≤ 3.7 % |
| RedMulE GEMM | 49,922 | 6.8 % | 理想值 M·K·N / 64，外加 62–174 周期 |
| DMA（X、W 输入；Y 输出） | 25,265 | 3.5 % | 约 16 字节/周期 |
| Spatz bias 加法 | 13,026 | 1.8 % | ≈ 306 + 0.48 M·N，误差 ≤ 4.1 % |
| alloc、启动/等待、同步及其他 | 17,278 | 2.4 % | 与精度无关 |
| **合计** | **729,146** | | 等于基线 profile |

im2col 主要是每个 K 行约 170 周期的固定开销。conv_7、conv_8 每个 tile 只有 N = 16 列，降低精度能缩小的逐元素部分只占它们 im2col 时间的约 10 %；conv_1、conv_2（N = 256）约占 60 %。

## 4. 各部分随精度如何变化

| 部分 | 模型 |
|---|---|
| X、W 的 DMA | 按字节数缩放（每次传输 100 周期的启动开销不缩放）。drop-in 时 X 仍为 FP16 |
| CV32 bias 广播 | 不变（写 FP16 的 C 矩阵）；`fused` 选项把它去掉（bias 在 Spatz 的 bias 阶段按通道加） |
| im2col / 打包 | 只有逐元素部分按 Spatz 的元素宽度缩放（Spatz 最小 8 位）；每行和每次任务的开销不变 |
| 转换 / 拆半字节 | 每个元素一次 Spatz 逐元素运算，0.48 周期。drop-in：im2col 后把 B 转成 GEMM 格式；4 位激活：再加一次打包（W4A4）或解包（W8A4），因为 RVV 没有 4 位类型 |
| RedMulE GEMM | 理想值 / MAC 速率倍数 + 实测的固定开销。倍数：FP16 1、**FP8 1**（GVSoC：`elem_size` = 1 时每次迭代处理的元素和用的周期都加倍）、**W8A8 2、W4A4 4**（补丁：每个 16 位字装 2 个 INT8 或 4 个 INT4）。W8A4 / W4A8 按 W8A8 模式运行：4 位权重以 8 位存放，4 位激活以 4 位存放、由 Spatz 解包 |
| 启动 / 等待 | 不变 |
| bias 加法 | 整数 GEMM 的输出多一次反量化 |
| alloc、Y 的 DMA、同步等 | 不变（输出保持 FP16，供后面的 batch norm 使用） |

两个场景（激活放在哪里，决定 DMA、im2col 和转换的开销）：

- **drop-in**：只改卷积本身，激活在 L2 中和 im2col 时仍为 FP16，Spatz 再把 B 转成 GEMM 的格式；权重离线转换。
- **lowprec**：激活以该层的激活格式存放，由产生它的节点顺带量化（这部分开销不计）；DMA 和 im2col 处理更少的字节。

## 5. 延迟查找表

[results/latency_lut.csv](results/latency_lut.csv) 共 216 行：9 层 × 6 种格式 × 2 个场景 × bias 广播（保留 / 去掉）。前七列就是计划中的 `layer_id,M,K,N,format,gemm_cycles,total_cycles`，后面是每个部分的周期和来源（`measured (GVSoC)` 或 `model from measured FP16`）。M、K、N 是每个 tile 实际提交给 RedMulE 的尺寸：M = C_out，K 补齐到 16，N = 每个 tile 的输出位置数。

lowprec 场景、保留 bias 广播时，每个卷积的总周期（最慢 tile；FP16 列为实测）：

| 层 | M×K×N | FP16 | FP8 | INT8 | W8A4 | W4A8 | INT4 |
|---|---|---:|---:|---:|---:|---:|---:|
| conv_0 | 16×32×256 | 54,333 | 49,512 | 50,446 | 54,281 | 50,446 | 53,749 |
| conv_1 | 16×144×256 | 116,800 | 93,166 | 90,516 | 107,648 | 90,516 | 105,297 |
| conv_2 | 16×144×256 | 116,380 | 92,783 | 90,132 | 107,261 | 90,132 | 104,912 |
| conv_3 | 32×16×64 | 27,420 | 25,853 | 26,576 | 26,811 | 26,576 | 26,444 |
| conv_4 | 32×144×64 | 66,596 | 59,255 | 57,930 | 61,848 | 57,930 | 60,577 |
| conv_5 | 32×288×64 | 112,457 | 98,647 | 95,018 | 103,617 | 95,018 | 101,050 |
| conv_6 | 64×32×16 | 22,106 | 21,267 | 21,500 | 21,618 | 21,500 | 21,356 |
| conv_7 | 64×288×16 | 74,776 | 70,417 | 68,603 | 70,567 | 68,603 | 68,866 |
| conv_8 | 64×576×16 | 138,278 | 130,324 | 126,206 | 130,548 | 126,206 | 127,142 |

W4A8 与 INT8 完全相同（同一个 W8A8 模式，权重同样以 8 位存放）。RedMulE GEMM 本身（`gemm_cycles` 列）：FP16 与 FP8 相同（例如 conv_8 为 9,284），INT8、W8A4、W4A8 约为一半（4,676），INT4 约为四分之一（2,372）。这个场景下 45 个"层 × 低精度格式"组合全部比 FP16 快。

drop-in 场景下，45 个组合中只有 7 个比 FP16 快：conv_6 的 FP8，以及 conv_7、conv_8 的 INT8、W4A8 和 INT4（K 大、N 小，GEMM 省下的周期超过了转换开销）。其余都更慢，例如 conv_1 用 INT8 为 131,672 周期，FP16 为 116,800。

## 6. 整网周期与 Amdahl 定律

![Network cycles](results/hw_cost/network_cycles.png)

整网周期 = 非卷积节点的实测周期 + 卷积的模型周期，再按比例换算到关闭 profiling 时实测的 774,200 周期上（[network_cycles.csv](results/hw_cost/network_cycles.csv)）。九个卷积用同一种格式时：

| 场景 | FP8 | INT8 | W8A4 | W4A8 | INT4 |
|---|---:|---:|---:|---:|---:|
| drop-in（激活保持 FP16，在 Spatz 上转换） | 0.94× | 0.95× | 0.89× | 0.95× | 0.90× |
| 低精度激活存放在 L2 | 1.12× | **1.15×** | 1.06× | 1.15× | 1.08× |
| 低精度激活 + 去掉 bias 广播 | 1.44× | **1.48×** | 1.34× | 1.48× | 1.37× |

只去掉 bias 广播、仍为 FP16 时：1.25×。

计划中的 Amdahl 示例假设 GEMM 占 80 %。在 MAGIA 上实测只占整网的 6.2 %：

- GEMM 加速 2 倍，整网只快 1 / (1 − 0.062 + 0.062 / 2) = 1.03×；
- GEMM 无限快，整网也只快 1.066×。

这回答了计划 6.2 的问题：im2col 仍用 FP16、输出要转回、数据搬运没有利用低精度时，整网反而变慢。收益来自数据格式，而不是乘法器。这也说明了为什么要参考 MP-OPU 的存储系统设计。

## 7. 用周期代价重新搜索

`search/greedy_search.py --cost cycles` 把代价从 BitOPs 换成第 4 节的周期（lowprec 场景，保留 bias 广播）。搜索规则不变（KL 排序、第一次超出预算就停、选出的策略只在 test 上评估一次），只是每一步允许把一层换成**任何**更便宜的格式：周期代价不像 BitOPs 那样分成整齐的档位。结果见 [greedy_cycles_search.md](results/greedy_cycles_search.md)。

![Greedy with cycle cost](results/greedy_cycles_search.png)

| 策略（在 val 上选） | conv_0 … conv_8 | BitOPs | 卷积周期 | 整网 | test Δ（95 % 区间） |
|---|---|---:|---:|---:|---:|
| 全 INT8 | I8 × 9 | 0.250 | 0.860 | 1.146× | +0.08 pp（±0.27） |
| 按 BitOPs 的贪心，0.5 pp | I8 I8 I8 I8 I8 8/4 8/4 I8 8/4 | 0.202 | 0.878 | 1.125× | −0.16 pp（±0.40） |
| 按 BitOPs 的贪心，1 pp | I8 8/4 8/4 I4 8/4 8/4 I4 8/4 8/4 | 0.128 | 0.932 | **1.066×** | −1.26 pp（±0.55） |
| **按周期的贪心，所有格式，0.5–2 pp** | **I8 I8 I8 F8 I8 I8 F8 I8 I8** | 0.250 | **0.859** | **1.147×** | **+0.02 pp（±0.27）** |
| 按周期的贪心，只用 INT8 / INT4 | I8 I8 I8 I4 I8 I8 I4 I8 I8 | 0.246 | 0.859 | 1.146× | +0.12 pp（±0.38） |
| 按周期的贪心，只用 FP16 / FP8，0.5 pp | 16 16 F8 F8 F8 F8 F8 F8 F8 | 0.418 | 0.918 | 1.080× | −0.06 pp（±0.38） |

代号：I8 = INT8（W8A8），F8 = FP8 E4M3，8/4 = W8A4，I4 = INT4（W4A4），16 = FP16。卷积周期相对实测 FP16，整网为相对 774,200 周期的加速比。全 FP16 在 test 上为 87.52 %。

- **按周期最优的就是"几乎全 INT8"。** 1.147× 只比全 INT8 的 1.146× 快 0.1 %，差别来自 conv_3、conv_6 这两个 1×1 捷径（几百周期）。在补丁的设计下，混合精度几乎省不了周期：4 位激活要在 Spatz 上打包或解包，4 位权重只能用 W4A4 模式，二者在大多数层都比 INT8 贵。
- **BitOPs 会误导。** BitOPs 从 0.25 降到 0.128 的策略，整网反而从 1.146× 降到 1.066×。
- **FP16 + FP8 只到 1.08×**（0.5 pp 预算）。FP8 的 GEMM 不比 FP16 快（GVSoC 规则），收益只来自数据变小。
- **用周期作代价时，HAQ 的位宽搜索失效。** 在周期最优策略的预算（0.8585）下，300 个 episode 都没找到满足预算的策略。原因是只用 INT8 / INT4 时最便宜的策略是 0.8594，比预算高 0.1 %，可行解根本不存在。更一般地说，HAQ 的预算规则只会降低位宽，而在这里降低位宽不一定省周期。按真实代价搜索时，动作空间应改成硬件支持的格式（FP16 / FP8 / W8A8 / W4A4），或把超出预算改成奖励中的惩罚。运行日志：`results/haq_cycles_run_infeasible.log`。
- **对 ResNet-8 和现在的 MAGIA，精度选择的答案很简单：全 INT8。** 真正的杠杆是 kernel（bias 广播 22 %、im2col 64 %）和激活的存放格式。这些改了以后（例如去掉 bias 广播后 im2col 的占比更大），各部分的比例会变，应该用同样的工具重新测量和搜索。

## 8. 局限与下一步

- **FP8 的 GEMM 周期是 GVSoC 计时规则的推算，不是实际运行。** 要实测，需要让 SDK 能提交 FP8 任务（寄存器路径的问题见 [FP8_DEPLOYMENT_STATUS.md](FP8_DEPLOYMENT_STATUS.md) 第 4 节），并把 FP8 改为 FP16 累加。之后用同样的打点脚本跑一次即可验证。
- **整数 GEMM 的周期按 RedMulE 补丁的设计推算**（W8A8 2×、W4A4 4×），没有计入补丁中"部分和限制在 INT16、按 job 分段再用 INT32 相加"带来的额外 job 和加法。要等整数通路接入 GVSoC 后实测，届时替换 `Assumptions` 中的 `int8_mac_factor` 和 `int4_mac_factor`。
- **lowprec 场景没有计入"产生激活的节点顺带量化"的开销**（假设融合在它已有的逐元素运算中），非卷积节点的周期保持 FP16 的实测值。
- im2col 中可缩放部分的比例来自九层拟合（单层误差 ≤ 11 %）；测量重复性约 ±3.5 %。
- 现在的 kernel 是串行的。即使 DMA 与计算完全重叠，也只能省下 DMA 所占的 3.5 %；更大的机会是 im2col（64 %，可考虑由 DMA 或 RedMulE 的 streamer 直接完成）和 bias 广播（22 %）。

## 复现

| 步骤 | 命令（在 `mixed_precision` 目录） | 用时 |
|---|---|---:|
| 1. GVSoC 上测 FP16 子阶段（WSL，两次） | `bash hw_cost/run_split_profile.sh results/hw_cost/fp16_split_run` | 每次约 5 分钟 |
| 2. 汇总实测拆分 | `python hw_cost/parse_fp16_breakdown.py` | 秒级 |
| 3. 模型、查找表、图 | `python profiling/cycle_model.py` | 秒级 |
| 4. 用周期代价做贪心搜索 | `python search/greedy_search.py --cost cycles --out-prefix greedy_cycles` | 约 25 分钟 |

| 文件 | 内容 |
|---|---|
| [results/hw_cost/fp16_breakdown.csv](results/hw_cost/fp16_breakdown.csv)、`.json` | FP16 实测拆分（每层最慢 tile）及两次运行的对比 |
| `results/hw_cost/fp16_split_run/`、`fp16_split_run2/` | 两次 GVSoC 运行的日志、打点结果、带打点的 kernel 源码、版本信息 |
| [results/latency_lut.csv](results/latency_lut.csv) | 延迟查找表（216 行） |
| [results/hw_cost/network_cycles.csv](results/hw_cost/network_cycles.csv) | 统一格式时的整网周期 |
| [results/hw_cost/model_parameters.json](results/hw_cost/model_parameters.json) | 拟合参数、全部假设、Amdahl 上限 |
| `results/hw_cost/*.png`、`.svg` | 两张图 |
