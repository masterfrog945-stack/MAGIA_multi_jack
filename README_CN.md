# ResNet-8 在 MAGIA 上的混合精度：逐层精度选择与 RTL 结果

2026-12-09 打包，内容与英文版 `README.md` 相同。包里有两部分：

1. **决定每层精度的软件。** 分两步：先在主机上做逐层敏感度分析和 BitOPs 预算下的搜索；再以 RTL 实测的延迟为预算，做 HAQ 式搜索。
2. **在 clocked MAGIA RTL 上用 dual-path RedMulE 得到的当前结果**（每个计算单元里有一个 FP16 FMA，外加一个 Jack 式的 INT4/INT8 单元），2026-12-08 测得：
   - 每个卷积在每个 tile 上的 GEMM 周期；
   - 9 个整网运行；
   - 用输出移位、每个 block 只发一个 job 的模式。

文件夹结构与 `master_thesis` 工作目录一致，脚本里的相对路径不用改。没有打包的内容见第 4 节。

| 文件夹 | 内容 |
|---|---|
| `mixed_precision/` | 第一步：主机端逐层敏感度（FP16 / FP8 E4M3 / INT8 / INT4），以及 BitOPs 预算下的贪心搜索和 HAQ（DDPG） |
| `resnet8_redmule/haq/` | 第二步：以 MAGIA RTL 实测的延迟表为预算，对每个 MAC 节点在 W4A4 和 W8A8 之间做 HAQ 式 DDPG 搜索；穷举核对；测试集报告 |
| `resnet8_redmule/int4/` | 优化后的 W4A4 权重和 bias 修正，第二步里所有 W4A4 层都复用它 |
| `resnet8_baseline/results/official/` | ResNet-8 的 ONNX 模型和参考输入输出，第二步和固件生成器都会用到 |
| `jack_redmule_hw/clocked/` | 从策略到固件：fixture 生成器、MAGIA 固件（`target/`）、RTL 运行脚本 |
| `jack_redmule_hw/model/` | 整数单元的逐位精确 Python 模型，fixture 生成器会用到 |
| `jack_redmule_hw/dualpath/` | 2026-12-08 的 dual-path RedMulE 结果：`results/SUMMARY.md`、GEMM 测试、整网运行、固件副本、分析脚本 |
| `jack_redmule_hw/mixed/results/rtl/` | 之前 in-FMA 版本的 RTL 运行（日志和 fixture），用来和 dual-path 结果对照 |
| `dual_path_redmule_2026-12-08/` | dual-path RedMulE 代码（2026-12-08 快照，即论文附录 B 的代码包）：`hw/` 是 Jack 式运算单元的 RTL、逐位一致的 Python 模型、testbench、RedMulE 和 GVSoC 补丁、检查脚本和说明文档；`fpga_synth/` 是 Vivado 综合流程和各个变体的报告。见其中的 `CONTENTS.md` 和 `hw/README.md` |

## 1. 每层精度是怎么定的

ResNet-8 有十个 MAC 节点：九个卷积和最后的全连接层，ONNX 节点编号是 0、3、6、10、11、14、18、19、22、28。一个**策略**给每个节点指定一种格式：

- 在 RTL 流程里，策略写成按节点顺序排列的十位数字，`4` 表示 W4A4，`8` 表示 W8A8；
- 例如 `8444484448` 表示节点 0、14、28 用 W8A8，其余七个用 W4A4；
- `all4`、`all8` 和 `all16`（RedMulE 的 FP16 模式）是三个统一精度的策略。

### 1.1 第一步：逐层敏感度和 BitOPs 搜索（`mixed_precision/`）

这一步只在主机上运行，用 PyTorch 伪量化研究九个卷积层，全连接层保持 FP16。模型是 SDK 里的 FP16 ONNX 模型（`models/resnet8_fp16.onnx`）。

- **数据划分：** 用 CIFAR-10 测试集中的 5,000 张图做决定，另外 5,000 张只用来报告结果。
- **敏感度**（`profiling/sensitivity.py`，`results/layer_sensitivity.md`）：每次只把一层降到 FP8 E4M3、INT8（W8A8）或 INT4（W4A4），并做了权重和激活分开的消融。
  - conv_0 直接处理原始图像，是最敏感的一层：INT4 下 −20.08 个百分点，FP8 下 −5.18 个百分点。
  - INT8 对每一层都安全（单层都在 ±0.10 个百分点以内，九层全部用 INT8 是 −0.12 个百分点）。
  - INT4 的损失主要来自权重，而不是激活。
  - 在每个敏感层上，INT8 都比 FP8 E4M3 好。
- **贪心搜索**（`search/greedy_search.py`，`results/greedy_search.md`）：代价是 BitOPs，用 KL 排序，第一次超出精度预算就停止。
  - 全 INT8 不掉精度，BitOPs 是 FP16 的 1/4。
  - INT8 再加上 conv_5/6/8 用 W8A4，可以到大约 1/5，测试集上 −0.16 个百分点。
- **HAQ**（`search/haq_search.py`，`results/haq_search.md`）：DDPG 分别给出权重和激活的位宽，奖励是 PTQ 精度，约束是 BitOPs 预算。
  - 在 INT4/INT8 的空间里它和贪心结果一致：在 0.128 BitOPs 处选出同一个策略；在 0.20 左右，精度相同时便宜 5%。
  - 允许 2 到 8 位之间的任意位宽只多出 +0.34 ± 0.61 个百分点，所以硬件只支持 4 位和 8 位几乎没有损失。

完整的中文说明在 `mixed_precision/README.md`，敏感度部分的英文总结在 `mixed_precision/SUMMARY_EN.md`。

### 1.2 第二步：在硬件支持的格式上，以延迟为预算做 HAQ（`resnet8_redmule/haq/`）

在 RTL 上运行的策略都是这一步选出来的。

- **每个节点的选择：** 十个 MAC 节点各自选 W4A4 或 W8A8，这是整数单元支持的两种格式，一共 1,024 个策略。
- **代价：** 每个节点一个延迟值，来自 clocked MAGIA RTL 上全 W4A4 和全 W8A8 两次运行（`build_latency_lut.py`，`results/latency_lut_rtl.json`）。把各节点的代价相加，对六个实测混合策略的预测误差都在 0.006% 以内。
- **搜索：** HAQ 式 DDPG（`search.py`，`cost.py`）。每个节点一个动作；如果一个前缀已经无法在预算内完成，就把它屏蔽掉；奖励是量化推理在验证集上的 Top-1。
- **预算和选择：** 预算取从全 W4A4 到全 W8A8 之间的 25%、50%、75% 三档，每档 3 个随机种子 × 300 个 episode。`select_policies.py` 只根据验证集选策略。
- **量化方式：**
  - 训练后量化（PTQ），校准数据固定不变；
  - W4A4 层复用 `resnet8_redmule/int4/` 里优化过的 W4A4 权重和 bias 修正；
  - W8A8 层的权重按行用最大绝对值定 scale。
- **数据：** 校准用训练集每类前 100 张，验证用每类接下来的 100 张，测试用 CIFAR-10 全部 10,000 张测试图，而且只在策略定下来之后才读测试集。
- **穷举核对：** `exhaustive.py` 和 `oracle.py` 给全部 1,024 个策略打分。三个 DDPG 选出的策略在满足预算的 113、512、911 个策略中分别排第 2、第 3、第 3，与最优值只差 0.0、0.3、0.1 个百分点。

| 预算 | DDPG 选出的策略 | RTL 周期 | 测试集 Top-1 |
|---|---|---:|---:|
| （全 W4A4） | `4444444444` | 11.47 M | 83.41% |
| 25% | `8444484448` | 13.60 M | 86.37% |
| 50% | `8448884448` | 14.66 M | 86.47% |
| 75% | `8448888888` | 16.72 M | 87.04% |
| （全 W8A8） | `8888888888` | 20.09 M | 87.28% |

节点 0 用 W8A8 最关键：验证集 Top-1 超过 90% 的 323 个策略里有 320 个都这样设置。完整说明见 `resnet8_redmule/haq/README.md`。

### 1.3 从策略到固件（`jack_redmule_hw/clocked/`）

`generate_haq_fixture.py --policy <策略>` 为一个策略生成 C 语言的 fixture。每一层包含：
- 打包好的权重；
- 激活量化的阈值；
- 每个通道的 scale、bias 和修正项；
- 发射计划（K 方向怎么切块、激活拆成几个 bit plane，保证每个 job 的累加和都放得进 INT16）；
- 每个通道累加结果的期望哈希值。

加上 `--out-shift` 后，它会改为利用 dual-path 引擎的输出移位，给每个 block 只安排一个 RedMulE job。固件是 `target/haq_mac.h` 和 `target/main.c`，`run_magia_rtl.sh` 负责在 clocked RTL 上编译和运行。

## 2. 在 clocked MAGIA RTL 上用 dual-path RedMulE 的结果（2026-12-08）

配置是 2×2 mesh，四个 CV32E40P 核（Zfinx），输入是 CIFAR-10 测试图 0。每次整网运行都输出 PASS，40 个（每 tile 每层）哈希值都与 Python 模型一致。完整报告见 `jack_redmule_hw/dualpath/results/SUMMARY.md`。

### 2.1 每个卷积在每个 tile 上的 RedMulE GEMM 周期

四个 tile 同时运行，输出错误数为 0。周期数与 RedMulE 单独的 testbench 逐周期相同。

| 节点 | GEMM M × K × N | FP16 | FP8 E4M3 | INT8 | INT4 |
|---|---|---:|---:|---:|---:|
| 0 | 16 × 32 × 256 | 2,170 | 1,317 | 1,317 | 1,317 |
| 3、6（各自） | 16 × 144 × 256 | 9,338 | 4,964 | 4,964 | 2,653 |
| 10 | 32 × 16 × 64 | 677 | 677 | 677 | 677 |
| 11 | 32 × 144 × 64 | 4,698 | 2,500 | 2,500 | 1,357 |
| 14 | 32 × 288 × 64 | 9,306 | 4,698 | 4,698 | 2,500 |
| 18 | 64 × 32 × 16 | 586 | 357 | 357 | 357 |
| 19 | 64 × 288 × 16 | 4,682 | 2,378 | 2,378 | 1,268 |
| 22 | 64 × 576 × 16 | 9,290 | 4,682 | 4,682 | 2,378 |
| **九个卷积合计** | | **50,085** | **26,537** | **26,537** | **15,160** |

九个卷积合计，在 RedMulE 内部 INT4 比 FP16 快 3.30 倍，INT8 和 FP8 快 1.89 倍。

### 2.2 整网，精确计划（计划和核上代码与 in-FMA 运行相同）

| 策略 | 周期，dual-path | 周期，in-FMA | 相对 FP16 | 测试集 Top-1 |
|---|---:|---:|---:|---:|
| FP16（`all16`） | 9,327,479 | 9,401,364 | — | 87.13% |
| 全 W4A4 | 11,467,753 | 相同 | +23% | 83.41% |
| `8444484448` | 13,595,169 | 相同 | +46% | 86.37% |
| `8448884448` | 14,658,060 | 相同 | +57% | 86.47% |
| `4848484848` | 15,884,724 | 相同 | +70% | 83.70% |
| `8488884448` | 16,390,833 | 相同 | +76% | 86.81% |
| `8448888888` | 16,717,147 | 相同 | +79% | 87.04% |
| `8888888448` | 18,174,953 | 相同 | +95% | 86.89% |
| 全 W8A8 | 20,091,197 | 相同 | +115% | 87.28% |

- **整数策略：** 八次运行的周期与 in-FMA 完全相同，每个节点都一样。
- **FP16：** 比 in-FMA 快 0.79%，只是因为 GCC 生成的核上代码略有不同（寄存器分配和指令调度），与 RedMulE 无关。

### 2.3 用输出移位、每个 block 一个 RedMulE job

dual-path 引擎内部保留 INT32 累加和，输出时可以除以 2^s。这样一个 W8A8 block 只需要一个 job，而不是 2 到 8 个。精度在全部 10,000 张测试图上重新评估。

| 策略 | 精确计划 | 每 block 一个 job | 变化 | 每 tile 的 job 数 | Top-1，精确 → 一个 job |
|---|---:|---:|---:|---:|---|
| 全 W4A4 | 11,467,753 | 11,400,920 | −0.6% | 21 → 21 | 83.41% → 83.41% |
| `8444484448` | 13,595,169 | 11,734,286 | −13.7% | 28 → 21 | 86.37% → 86.24% |
| `8448884448` | 14,658,060 | 12,300,989 | −16.1% | 32 → 21 | 86.47% → 86.58% |
| `4848484848` | 15,884,724 | 12,542,195 | −21.0% | 40 → 21 | 83.70% → 83.70% |
| `8488884448` | 16,390,833 | 12,700,609 | −22.5% | 44 → 21 | 86.81% → 86.78% |
| `8448888888` | 16,717,147 | 12,927,181 | −22.7% | 43 → 21 | 87.04% → 87.05% |
| `8888888448` | 18,174,953 | 13,205,624 | −27.3% | 57 → 21 | 86.89% → 86.79% |
| 全 W8A8 | 20,091,197 | 13,725,367 | −31.7% | 67 → 21 | 87.28% → 87.28% |

八个策略的 Top-1 变化都不超过 0.13 个百分点。

### 2.4 为什么整网仍然是 FP16 最快

**RedMulE 只占很小一部分时间。** 任何一次运行里，RedMulE 每个 tile 最多忙 83k 个周期，不到整网时间的 1%。其余时间都是 CV32 核在准备数据。以 tile 0 上的节点 3 为例：
- FP16：核上的 MAC 阶段用了 1,396,464 个周期，RedMulE 只用了 9,338 个；
- W4A4：核上用了 1,744,146 个周期，RedMulE 只用了 2,653 个。

**整数路径让核对每个元素做更多的事：**
- 每个输入都要用阈值查找来量化；
- 每个 im2col 元素都要做一次读-改-写，把 4 位或 8 位编码打包进 16 位字；
- 精确计划下的 W8A8 还需要额外的 job，每个 job 的结果都要在核上累加；
- 最后要把 INT32 累加和转回 FP32。

**瓶颈在固件，而不在整数运算本身。** 之前只支持 W4A4 的内核跑完整网只用了 7.31 M 周期。要去掉核上的数据准备，需要：
- 层与层之间直接传整数激活；
- 在 RedMulE 的输出级做重新量化；
- 用 DMA 或 streamer 完成 im2col。

## 3. 详细文档

- `mixed_precision/README.md`（中文）：第一步的完整说明，包括消融实验、多层组合和硬件代价模型。
- `mixed_precision/SUMMARY_EN.md`：逐层敏感度，英文。
- `mixed_precision/HARDWARE_COST_MODEL.md`、`FP8_DEPLOYMENT_STATUS.md`：代价模型，以及 FP8 在 GVSoC 上的部署状态。
- `resnet8_redmule/haq/README.md`：第二步，包括 RTL 验证、延迟表、搜索和测试结果。
- `resnet8_redmule/int4/README.md`：W4A4 权重优化。
- `jack_redmule_hw/dualpath/results/SUMMARY.md`：dual-path 的 RTL 结果，另见 `v2/v2_tables.md` 和 `network/codegen_check.md`。

## 4. 没有打包的内容，以及如何复现

- **CIFAR-10 数据包。** 两步都读取相对于包根目录的 `tmp/resnet8-cifar-10-verified.tar.gz`（170 MB，MD5 `c32a1d4ab5d03f1284b67883e8d87530`）。`mixed_precision/data/cifar10.py` 第一次使用时会从它重建缓存 `cifar10_cache.npz`。
- **Python 环境。** 第一步需要的包列在 `mixed_precision/requirements.txt`。第二步把 BLAS 线程数固定为 24（`resnet8_redmule/haq/blas_threads.py`），校准结果依赖这个设置。
- **硬件相关目录。** 以下没有打包：
  - MAGIA RTL 目录（MAGIA `34e5023`）、SDK（`20bb60c`）和 Verilator 环境，都在 WSL 里；
  - RedMulE 源码本身：把 `dual_path_redmule_2026-12-08/hw/redmule_patch/` 打到 `pulp-platform/redmule` 的 `7fa9fbe8` 上；
  - `dual_path_redmule_2026-12-08/hw/` 的编译输出和测试向量（`make vectors` 可以重新生成）。

  `dual_path_redmule_2026-12-08/fpga_synth/runs/` 下的 Vivado 日志和报告里，Windows 用户目录名和主机名已替换为 `<user>` 和 `<host>`。

  部分运行脚本里用的是 WSL 绝对路径（`~/master_thesis/...`）。
- **旧的固件结果。** `jack_redmule_hw/clocked/results/` 没有打包（17 MB 的旧运行）。这里用到的 RTL 日志在 `jack_redmule_hw/mixed/results/rtl/` 和 `jack_redmule_hw/dualpath/results/`。

## 5. 注意事项

- **两步用的数据划分不同。** 第一步用 CIFAR-10 测试集的 5,000 张图做决定。第二步用校准之外的 1,000 张训练图做决定，在完整测试集上报告。所以第二步的验证集 Top-1 比测试集高 3.7 到 6.2 个百分点。
- **只做了 PTQ。** 量化后没有对任何策略做微调。
- **周期数来自一张测试图。** 周期数对输入数据的依赖很弱，大约 2%。
- **整数策略的周期描述的是这版固件在 MAGIA 上的表现。** 其中大部分是核上的数据准备，不是 RedMulE 本身的代价；RedMulE 本身的代价见第 2.1 节。
- **一个 job 的模式改变了舍入方式。** 它把每个 W8A8 累加和舍入到 2^s 的整数倍，所以它的精度是单独测的，见第 2.3 节。
