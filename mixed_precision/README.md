# ResNet-8 混合精度软件实验：Phase 1 与逐层敏感度分析

本目录在主机上用 PyTorch 模拟不同精度对 ResNet-8 准确率的影响，**不修改** MAGIA、GVSoC、RedMulE RTL 或现有部署代码。模型就是 MAGIA SDK 随附、当前 allconv 基线使用的 FP16 ONNX（SHA-256 `d3429b37…`）。2026-11-29 在 Windows 上完成全部运行。

## 结论速览

在 5,000 张验证图片（val，见下文）上，全 FP16 Top-1 为 **86.84 %（4,342 / 5,000）**。每次只降低一层，其余八层保持 FP16：

| 层 | ONNX 节点 | 类型 | MAC 占比 | FP8 E4M3 | INT8 (W8A8) | INT4 (W4A4) |
|---|---:|---|---:|---:|---:|---:|
| conv_0 | 0 | 3×3/1，输入为图像 | 3.5 % | **−5.18** | +0.02 | **−20.08** |
| conv_1 | 3 | 3×3/1 | 18.9 % | −0.36 | −0.10 | **−3.50** |
| conv_2 | 6 | 3×3/1 | 18.9 % | −0.12 | −0.08 | −0.94 |
| conv_3 | 10 | 1×1/2 捷径 | 1.0 % | −0.10 | +0.04 | −0.04 |
| conv_4 | 11 | 3×3/2 | 9.4 % | −0.52 | 0.00 | **−2.44** |
| conv_5 | 14 | 3×3/1 | 18.9 % | +0.08 | 0.00 | −0.56 |
| conv_6 | 18 | 1×1/2 捷径 | 1.0 % | −0.02 | +0.06 | +0.28 |
| conv_7 | 19 | 3×3/2 | 9.4 % | 0.00 | −0.06 | −0.66 |
| conv_8 | 22 | 3×3/1 | 18.9 % | −0.26 | −0.08 | −0.92 |

单位为百分点（pp），相对全 FP16。正负 0.1–0.3 pp 以内的变化多数落在 95 % 配对置信区间内，属于噪声（每格的区间见 [layer_sensitivity.csv](results/layer_sensitivity.csv)）。

![Layer sensitivity](results/layer_sensitivity.png)

1. **INT8 对每一层都安全。** 九层单独 INT8 的变化都在 ±0.10 pp 以内；九层同时 INT8 为 86.72 %（−0.12 pp，区间 ±0.27）。
2. **conv_0 最敏感。** 它的输入是 0–255 的原始像素，每个输出通道只有 27 个权重。INT4 时损失 20 pp，FP8 时损失 5 pp。INT8 激活用 scale = 1 时正好无损表示 8 位像素，所以 conv_0 适合 INT8 或 FP16，不适合 FP8。
3. **INT4 的损失主要来自权重，而不是激活。** 只把权重降到 INT4（W4/A16）时，conv_0、conv_1、conv_4 分别损失 17.7、3.1、2.5 pp；只把激活降到 INT4（W16/A4）时，除 conv_0（5.8 pp）外都不到 0.5 pp。后续 HAQ 应把权重位宽和激活位宽分开搜索。
4. **同为 8 位，INT8 在每个敏感层都优于 FP8 E4M3。** E4M3 只有 3 位尾数，相对步长最大 12.5 %；这个带 BN 的小网络的激活最大只有 7–16（conv_0 除外），用不上 FP8 的动态范围。
5. **1×1 捷径卷积（conv_3、conv_6）几乎不敏感**，但它们只占 1 % 的 MAC，降精度的收益也很小。
6. **当前 GVSoC 的 FP8 不能直接用于部署实验。** SDK 固定配置 FP16；模型中的 FP8 GEMM 用 FP8 做累加，而且转换函数在尾数进位时出错（第 5.3 节）。按 GVSoC 原样计算时，**只要一个 3×3 层用它，准确率就损失 30–70 pp**；改成 FP16 累加（官方 RedMulE 的设计）后，结果与上表的 FP8 列相同（第 6.4 节）。

多层组合不是简单相加（第 7 节）：conv_0 保持 INT8、其余八层 FP8 时只损失 0.76 pp；但其余八层 INT4 时损失 11.40 pp，比单层损失之和（8.8 pp）更大。

## 1. 目录结构

```text
mixed_precision/
├── README.md                  本文件
├── requirements.txt           依赖（CPU 版 PyTorch）
├── evaluate.py                在 CIFAR-10 上评估一个精度策略
├── data/cifar10.py            读取数据、固定的 calib / val / test 划分（首次运行生成 data/cifar10_cache.npz）
├── models/
│   ├── resnet8_fp16.onnx      SDK 随附的 FP16 模型（复制自 resnet8_baseline/results/official）
│   ├── checkpoint.pth         同一组参数的 PyTorch 版本（FP16 值无损存为 FP32），供以后 QAT/HAQ 微调
│   └── resnet8.py             按 ONNX 节点顺序重建的 PyTorch 网络，并与 ONNX Runtime 核对
├── quantization/
│   ├── int_quant.py           INT8 / INT4 / 任意位宽的对称量化、校准、INT4 打包
│   ├── fp_quant.py            FP16 / FP8 E4M3 / E4M3FN / E5M2 舍入，以及 GVSoC FP8 转换的逐位复现
│   └── mixed_quant.py         读取策略 JSON，为每一层挂上量化器，可选逐次舍入的累加
├── profiling/
│   ├── layer_info.py          每层形状、MAC、GEMM 尺寸（只依赖 onnx + numpy）
│   ├── sensitivity.py         逐层敏感度实验与消融实验
│   ├── hardware_cost.py       每层每种精度的存储量、BitOPs 和已测得的 FP16 周期
│   ├── cycle_model.py         硬件代价模型：延迟查找表 results/latency_lut.csv（第 13 节）
│   ├── magia_fp16_check.py    与 MAGIA GVSoC 的逐图预测对比（FP32 / FP16 累加）
│   └── fp8_deployment_check.py  FP8 部署六个步骤的主机端检查（见 FP8_DEPLOYMENT_STATUS.md）
├── hw_cost/                   GVSoC 上测量 FP16 子阶段的脚本（WSL），及其汇总（第 13 节）
├── search/
│   ├── greedy_search.py       贪心混合精度搜索（第 11 节）
│   └── haq_search.py          HAQ：DDPG 强化学习搜索（第 12 节）
├── configs/
│   ├── precision_policy.json  示例策略（Phase 2 计划中的例子，补全为十层）
│   ├── searched/              贪心搜索选出的策略
│   ├── fp16_baseline.json     全 FP16
│   ├── all_convs_{int8,fp8,int4}.json、conv0_int8_rest_{fp8,int4}.json   组合实验
│   └── data_split.json        冻结的数据划分（图片索引及哈希）
└── results/                   所有输出，见第 9 节
```

`deployment/`（导出 ONNX/策略）属于下一阶段，还没有创建。

## 2. 运行方法

本次实际在 Windows PowerShell 中运行。环境已经建在 `.venv`（Python 3.12.10、torch 2.15.0+cpu、onnx 1.23.2、onnxruntime 1.32.0）。在本目录执行：

```powershell
.\.venv\Scripts\python.exe profiling\layer_info.py models\resnet8_fp16.onnx
```

```powershell
.\.venv\Scripts\python.exe profiling\sensitivity.py
```

```powershell
.\.venv\Scripts\python.exe profiling\sensitivity.py --ablation
```

```powershell
.\.venv\Scripts\python.exe evaluate.py --policy configs\precision_policy.json --split val
```

其他命令：`quantization\int_quant.py` 和 `quantization\fp_quant.py` 直接运行会打印示例表并执行自检；`models\resnet8.py` 重新生成 `checkpoint.pth` 并与 ONNX Runtime 对比；`evaluate.py --verify-onnx` 只做对比；`profiling\hardware_cost.py` 生成代价表；`profiling\magia_fp16_check.py` 与 MAGIA 逐图对比（约 3 分钟）。`evaluate.py --help` 列出全部量化选项（权重 scale 粒度、裁剪方法、FP8 scale、累加方式）。

在 WSL 中可以用同样的脚本（**没有在 WSL 中实际运行过**）。Windows 的 `.venv` 不能在 Linux 中使用，需另建环境：

```bash
cd /mnt/c/Users/17961/Desktop/joy/master_thesis/mixed_precision
python3 -m venv .venv-wsl && source .venv-wsl/bin/activate
pip install -r requirements.txt
python profiling/layer_info.py models/resnet8_fp16.onnx
```

数据默认读取 `../tmp/resnet8-cifar-10-verified.tar.gz`（MD5 `c32a1d4a…`，与之前 W4A4 实验相同），首次运行时校验 MD5 并生成 `data/cifar10_cache.npz`（31 MB）。

用时：主实验 28 次评估约 1.5 分钟；单次评估约 3 秒（5,000 张图）。逐次舍入累加的消融实验较慢（见第 6 节）。

## 3. 模型与数据

**模型。** [models/resnet8.py](models/resnet8.py) 读取 ONNX 的 30 个节点，按原顺序执行：9 个 Conv、7 个 BatchNormalization（ε = 0，部署时没有折叠进卷积）、Relu、3 个 Add、AveragePool、Reshape、Gemm、Softmax。步长为 2 的 3×3 卷积使用不对称 padding `[0, 0, 1, 1]`（TensorFlow `same`），这里先 `F.pad` 再卷积。为模拟 FP16 部署，每个节点的输出都舍入到 FP16。卷积偏置在 GEMM 之后再加，与 RedMulE allconv 路径一致。

核对结果（全部 10,000 张测试图）：

| 实现 | 正确数 | Top-1 |
|---|---:|---:|
| ONNX Runtime，FP16 模型（之前的 golden） | 8,718 | 87.18 % |
| 本目录的 PyTorch 模型，FP16 图 | 8,718 | 87.18 % |
| 两者预测相同的图片 | 9,997 / 10,000 | |

最终 softmax 概率的最大差别为 0.0083，来自 FP16 舍入顺序的差异。

**与 MAGIA 实测逐图对比。** GVSoC 上 RedMulE allconv 实测 8,712（87.12 %）。GVSoC 的 RedMulE 和 Spatz 都在 FP16 中逐次累加（第 5.3 节），所以我把每个 MAC 层改成按 k 顺序、每步舍入到 FP16 的累加，在全部 10,000 张图上和 `resnet8_redmule/results/cifar10-predictions.csv` 逐图比较（`python profiling/magia_fp16_check.py`，[结果](results/magia_fp16_check.json)）：

| 本目录的模拟 | 正确数 | 与 MAGIA 预测相同 | 与 ORT 预测相同 | 用时 |
|---|---:|---:|---:|---:|
| FP32 累加（默认） | 8,718 | 9,984 | 9,997 | 13 s |
| FP16 逐次累加 | 8,715 | 9,984 | 9,989 | 136 s |

FP16 累加让正确数更接近 MAGIA，但逐图一致数没有提高，两种情况下都有 16 张图与 MAGIA 不同。所以剩下的差别不只来自累加，还来自没有模拟的 FP16 细节：Spatz 上 BN 的分步计算、平均池化和 softmax 的 FP16 实现、im2col 的 K 顺序等。本目录的敏感度结果因此是"主机 FP16 参考"上的结果，与 GVSoC 在 99.84 % 的图片上预测相同。

**数据划分。** MLCommons 发布的权重和本机 500 轮重训都用了全部 50,000 张训练图，所以训练集里没有模型没见过的图片，不能当验证集。这里把 10,000 张测试图按类别均匀、随机种子 2026 固定分成两半：

| 名称 | 来源 | 张数 | 用途 |
|---|---|---:|---|
| calib | 训练集每类前 100 张（与之前 W4A4 实验相同） | 1,000 | 统计激活范围、选择裁剪值 |
| val | 测试集，每类随机 500 张 | 5,000 | **所有精度决策**（本文全部结果） |
| test | 测试集中剩下的 5,000 张 | 5,000 | 只用来报告最终选定的策略 |
| test_full | 全部测试集 | 10,000 | 只用于和之前 87.12 % / 87.18 % 对照 |

索引和哈希冻结在 [configs/data_split.json](configs/data_split.json)。之后每次运行都会检查划分是否一致。

**统计方式。** 每个配置都和全 FP16 在同一批图片上配对比较。表中给出变化量、95 % 配对置信区间、丢失与新增正确的图片数、预测一致率，以及 logits 的平均 KL 散度（比 Top-1 更平滑的敏感度指标）。5,000 张图时，1 张图等于 0.02 pp。

## 4. 每层信息（3.2）

`python profiling/layer_info.py models/resnet8_fp16.onnx` 的输出（[layer_info.csv](results/layer_info.csv)）：

| 层 | 节点 | 输入 | 权重 | 核/步长 | 输出 | M | K | N | MACs | RedMulE 每 tile M×K×N |
|---|---:|---|---|---|---|---:|---:|---:|---:|---|
| conv_0 | 0 | 1×3×32×32 | 16×3×3×3 | 3×3/1 | 1×16×32×32 | 1024 | 27 | 16 | 442,368 | 16×32×256 |
| conv_1 | 3 | 1×16×32×32 | 16×16×3×3 | 3×3/1 | 1×16×32×32 | 1024 | 144 | 16 | 2,359,296 | 16×144×256 |
| conv_2 | 6 | 1×16×32×32 | 16×16×3×3 | 3×3/1 | 1×16×32×32 | 1024 | 144 | 16 | 2,359,296 | 16×144×256 |
| conv_3 | 10 | 1×16×32×32 | 32×16×1×1 | 1×1/2 | 1×32×16×16 | 256 | 16 | 32 | 131,072 | 32×16×64 |
| conv_4 | 11 | 1×16×32×32 | 32×16×3×3 | 3×3/2 | 1×32×16×16 | 256 | 144 | 32 | 1,179,648 | 32×144×64 |
| conv_5 | 14 | 1×32×16×16 | 32×32×3×3 | 3×3/1 | 1×32×16×16 | 256 | 288 | 32 | 2,359,296 | 32×288×64 |
| conv_6 | 18 | 1×32×16×16 | 64×32×1×1 | 1×1/2 | 1×64×8×8 | 64 | 32 | 64 | 131,072 | 64×32×16 |
| conv_7 | 19 | 1×32×16×16 | 64×32×3×3 | 3×3/2 | 1×64×8×8 | 64 | 288 | 64 | 1,179,648 | 64×288×16 |
| conv_8 | 22 | 1×64×8×8 | 64×64×3×3 | 3×3/1 | 1×64×8×8 | 64 | 576 | 64 | 2,359,296 | 64×576×16 |
| fc | 28 | 1×64 | 64×10 | – | 1×10 | 1 | 64 | 10 | 640 | （在 Spatz 上） |

合计 12,501,632 MACs / 图。

- **编号注意：** ONNX 中 1×1 捷径卷积排在同一级的 3×3 步长 2 卷积之前，所以 conv_3 是节点 10（捷径），conv_4 才是节点 11。本目录所有层名都按 ONNX 顺序。
- **两种 GEMM 记法。** 计划中的记法是 M = 输出位置数、K = C_in·kh·kw、N = C_out。现有 allconv kernel 中 RedMulE 的记法是 M = C_out、K 补齐到 16 的倍数、N = 每个 tile 的输出位置数（2×2 tile 各算四分之一）。最后一列和 `resnet8_redmule/results/allconv-diagnostic/dispatch.json` 中实测的 36 个 RedMulE 任务完全一致。
- 九个卷积都不是分组卷积（group = 1）；脚本遇到分组卷积会把它记成 group 个独立 GEMM。

## 5. 量化方法（3.3、3.4）

### 5.1 整数（[int_quant.py](quantization/int_quant.py)）

- **权重：** 对称窄范围，Q_max = 2^(b−1) − 1，INT8 为 [−127, 127]，INT4 为 [−7, 7]，四舍五入取偶。默认**每个输出通道一个 scale**，即按通道取 max|W|。计划中的公式（整个张量一个 scale）用 `weight_granularity: tensor` 选用。
- **激活：** 每个张量一个 scale。ResNet-8 每个卷积的输入都非负（像素、ReLU 输出），所以用无符号范围 [0, 2^b − 1]；若校准时出现负值，自动改用对称范围。裁剪值在 1,000 张训练图上搜索，在 0.1–1.0 × max 之间选重建均方误差最小的值（`act_calibration: mse`，也可选 `max`、`percentile`）。
- conv_0 的 INT8 裁剪值正好是 255，scale = 1，像素无损。INT4 时为 249.9，相当于把 0–255 分成 16 级。其余层的激活最大值在 7.5–16.4 之间，INT8 裁剪约为 0.7 × max，INT4 约为 0.4 × max（全部数值见 [layer_sensitivity_meta.json](results/layer_sensitivity_meta.json)）。

`python quantization/int_quant.py` 会复现计划中的示例。INT4 时 scale = 0.117143，四个权重的整数码为 −7、−3、1、6，误差为 0、0.0014、0.0029、0.0229。INT4 码暂时存在 int8 里，`pack_int4()` / `unpack_int4()` 负责每字节打包两个，以后导出时使用。

这里是 fake quantization：量化后立即反量化，网络仍用浮点计算。它衡量准确率，但不能证明周期会减少，也不模拟整数累加的溢出、requantization 的舍入或饱和。

### 5.2 浮点（[fp_quant.py](quantization/fp_quant.py)）

| 名称 | 符号/指数/尾数 | bias | 最大值 | 说明 |
|---|---|---:|---:|---|
| FP16 | 1/5/10 | 15 | 65504 | 当前基线 |
| FP8_E4M3（`FP8` 的默认含义） | 1/4/3 | 7 | **240** | IEEE 风格，指数全 1 留给 Inf/NaN。GVSoC LightRedmule v2 的 `fp8e4m3_to_float` 和 FPnew 的 FP8ALT 都是这种格式 |
| FP8_E4M3FN | 1/4/3 | 7 | 448 | OCP / NVIDIA 格式，没有 Inf |
| FP8_E5M2 | 1/5/2 | 15 | 57344 | |

舍入为最近偶数，支持非规格化数，默认溢出时饱和到 ±最大值。自检已对照 PyTorch：FP16 与 `torch.half` 在 2^−30 到 2^20 范围内的 20 万个随机数上逐位一致；E5M2、E4M3FN 和 E4M3（在 ±240 内）与 `torch.float8_*` 一致。`encode_fp8` / `decode_fp8` 对全部 256 个码字往返一致。

FP8 默认**直接转换、不加 scale**（`fp8_scaling: none`），即硬件只切换格式、不增加软件步骤时的情况。`fp8_scaling: pow2` 会按校准的最大值乘一个 2 的幂，只改变上溢和下溢，不改变相对精度；这个 scale 可以合并进后面的 BN。

### 5.3 FP8 在当前 GVSoC 中实际是什么样

计划要求先确认 SDK 和 GVSoC 是否真正实现了 FP8。我检查了 WSL 中 `~/master_thesis/magia-sdk-resnet8`（SDK `20bb60c2`、GVSoC `b64a8405`，与基线固定的提交相同，LightRedmule 文件未修改）。文件 `gvsoc/pulp/pulp/light_redmule/light_redmule_v2.cpp`：

1. **SDK 只配置 FP16。** `targets/magia/include/utils/redmule_isa_utils.h:110` 中 `arith_reg = (0b001 << 10) | (0b001 << 7)`，即 0x480。
2. **寄存器接口到不了 FP8。** 第 1365 和 1479 行把 ARITH 寄存器映射为 `op_foramt_parser((value == 0x480) ? 9 : 0)`：0x480 选 FP16，其他任何值得到 0，在 `op_foramt_parser`（第 1082 行）中触发 fatal。第 1446 行的 MCFG1 也只在输入、输出格式都为 1（FP16）时才设置格式。FP8 只能通过 XIF 指令路径（`arg_d = 8`，第 1129–1130 行）选中。
3. **FP8 GEMM 在 FP8 中累加。** `matmul_fp8e4m3`（第 2240 行）每做一次乘加，就调用 `fp8e4m3_fma`（第 2231 行）：先转成 float 计算 a·b + c，再立刻转回 FP8。所以 K 最多 576 项的部分和每一步都只有 3 位尾数。这与 RedMulE 官方说明（FP8 先 cast 到 FP16 再计算）不同。
4. **`float_to_fp8e4m3`（第 2202 行）有三个问题：**
   - 第 2226 行 `roundf((mantissa − 0.5f) · 16)` 舍入到 8 时，`& 0x07` 会把它截成 0，却不进位到指数。于是有效数 ≥ 1.9375 的值被**减半**，例如 1.95 → 1.0、3.9 → 2.0、250 → 128。
   - 第 2221 行在 |x| ≥ 256 时返回 Inf，不饱和到 240。
   - `roundf` 是远离零舍入，不是最近偶数，例如 100 → 104（最近偶数应为 96）。
5. **FP16 也是逐次舍入累加。** `fp16_fma`（第 2106 行）用 flexfloat (5, 10) 做融合乘加，累加器本身就是 FP16。这**不足以**解释 MAGIA 87.12 % 与 ONNX Runtime 87.18 % 的差别，见第 3 节的检验。
6. **整数没有接通。** `matmul_int8` / `matmul_uint8`（第 2160 行起）存在，但 `op_foramt_parser` 只返回 FP16 或 FP8，所以整数 GEMM 不可达，也没有 INT4。

[fp_quant.py](quantization/fp_quant.py) 中的 `gvsoc_fp8_e4m3()` 逐位复现了第 4 点（自检中 1.95 → 1.0、250 → 128、300 → Inf）。[mixed_quant.py](quantization/mixed_quant.py) 的 `accumulation` 选项可以模拟按 k 顺序、每步舍入的累加：`fp16`、`fp8_e4m3`（正确舍入并饱和）、`fp8_e4m3_gvsoc`（GVSoC 原样）。第 6 节用它们量化了上述问题的影响。

另外，在 XIF 路径中选中 FP8 时 `elem_size` 变为 1，每次从 TCDM 取的元素数（`bandwidth / elem_size`）翻倍。计算周期如何随格式变化，我没有核查，所以 FP8 能否让乘法吞吐翻倍、还是只节省数据搬运，需要实测。

## 6. 消融实验

`python profiling/sensitivity.py --ablation`，结果在 [layer_sensitivity_ablation.csv](results/layer_sensitivity_ablation.csv) 和 [layer_sensitivity.md](results/layer_sensitivity.md)。仍然每次只改一层。

共 121 次评估（另加 1 次基线），约用时 17 分钟，其中逐次舍入累加的实验每层需要 10–90 秒。

### 6.1 损失来自权重还是激活

| 层 | W4/A16 | W16/A4 | W8/A16 | W16/A8 | W-E4M3/A16 | W16/A-E4M3 |
|---|---:|---:|---:|---:|---:|---:|
| conv_0 | **−17.74** | **−5.82** | +0.02 | 0.00 | **−3.60** | **−2.34** |
| conv_1 | **−3.10** | −0.38 | −0.18 | +0.02 | −0.48 | +0.12 |
| conv_2 | −1.12 | −0.04 | +0.02 | −0.04 | 0.00 | −0.04 |
| conv_3 | −0.08 | −0.02 | +0.02 | 0.00 | −0.14 | −0.06 |
| conv_4 | **−2.52** | −0.10 | −0.04 | −0.04 | −0.40 | +0.02 |
| conv_5 | −0.54 | −0.42 | +0.06 | 0.00 | +0.24 | −0.04 |
| conv_6 | +0.30 | −0.04 | +0.08 | +0.02 | +0.02 | −0.06 |
| conv_7 | −0.62 | −0.16 | −0.02 | 0.00 | −0.08 | −0.10 |
| conv_8 | −0.76 | −0.18 | 0.00 | −0.06 | −0.06 | −0.02 |

- 4 位时，除 conv_0 和 conv_5 外，损失几乎都来自权重；INT4 激活（MSE 裁剪）在内部各层只损失 0–0.4 pp。
- 8 位整数时，权重和激活都不重要。
- conv_0 的 FP8 损失两边都有：权重 3.6 pp，像素激活 2.3 pp。
- 结论：HAQ 动作空间应让权重位宽和激活位宽分开；如果硬件允许两者不同，W8A4 比 W4A8 更安全。

### 6.2 INT 权重：每通道 scale 还是每张量 scale

| 层 | INT8 每通道（主表） | INT8 每张量 | INT4 每通道（主表） | INT4 每张量 |
|---|---:|---:|---:|---:|
| conv_0 | +0.02 | −0.02 | −20.08 | −18.50 |
| conv_1 | −0.10 | −0.16 | −3.50 | **−8.88** |
| conv_2 | −0.08 | −0.02 | −0.94 | **−5.24** |
| conv_3 | +0.04 | +0.06 | −0.04 | −0.46 |
| conv_4 | 0.00 | −0.06 | −2.44 | −2.36 |
| conv_5 | 0.00 | +0.02 | −0.56 | **−2.06** |
| conv_6 | +0.06 | 0.00 | +0.28 | −0.42 |
| conv_7 | −0.06 | −0.22 | −0.66 | −1.26 |
| conv_8 | −0.08 | +0.08 | −0.92 | **−2.04** |

INT8 用计划中的每张量 scale 就够了；INT4 必须用每输出通道 scale（conv_1 从 −3.5 恶化到 −8.9 pp）。每通道 scale 在部署时可以合并进后面的 BN，不增加 RedMulE 的工作。

### 6.3 FP8 格式

| 层 | E4M3 直接转换（主表） | E4M3 + 2 的幂 scale | E5M2 |
|---|---:|---:|---:|
| conv_0 | −5.18 | −4.98 | **−12.28** |
| conv_1 | −0.36 | −0.36 | −1.86 |
| conv_4 | −0.52 | −0.50 | −0.16 |
| 其余六层 | −0.26 … +0.08 | −0.28 … +0.12 | −0.24 … +0.18 |

E5M2 多出的动态范围用不上，少一位尾数在 conv_0、conv_1 上明显更差。2 的幂 scale 几乎不改变结果，说明 conv_0 的损失主要来自 3 位尾数，像素 241–255 饱和到 240 只占很小一部分。E4M3 是合适的 FP8 格式，且不需要额外的 scale。

### 6.4 FP8 的累加精度（对应第 5.3 节的 GVSoC 问题）

FP8 E4M3 输入不变，只改变累加器：

| 层 | K | FP32 累加（主表） | FP16 累加 | FP8 累加，正确舍入 | FP8 累加，GVSoC 原样 |
|---|---:|---:|---:|---:|---:|
| conv_0 | 27 | −5.18 | −5.18 | −11.70 | **−70.08** |
| conv_1 | 144 | −0.36 | −0.38 | −1.98 | **−52.64** |
| conv_2 | 144 | −0.12 | −0.14 | −0.48 | **−30.52** |
| conv_3 | 16 | −0.10 | −0.08 | −0.14 | −0.14 |
| conv_4 | 144 | −0.52 | −0.52 | −1.34 | **−69.66** |
| conv_5 | 288 | +0.08 | +0.10 | −1.68 | **−68.44** |
| conv_6 | 32 | −0.02 | −0.02 | −0.12 | −0.74 |
| conv_7 | 288 | 0.00 | +0.02 | −2.06 | **−67.32** |
| conv_8 | 576 | −0.26 | −0.28 | −0.14 | **−49.00** |

- **FP16 累加与 FP32 累加的结果相同**（差别 ≤ 0.04 pp）。按 RedMulE 官方设计（FP8 输入先转成 FP16 再计算），主表的 FP8 数字成立。
- 即使正确舍入，FP8 累加器也让 3×3 层的损失变为 0.1–2.1 pp（conv_0 为 11.7 pp），多数层比 FP16 累加差。
- 当前 GVSoC 的实现只要用在一个 3×3 层上，准确率就跌到 17–56 %（随机猜测为 10 %）。只有 K 很小的 1×1 捷径卷积勉强可用。所以在用 GVSoC 测 FP8 的准确率或周期之前，必须先把 FP8 GEMM 改成在 FP16 中累加，并修正转换的进位。

### 6.5 最后的 fc 层

fc（节点 28，640 MACs，目前在 Spatz 上运行）：FP8 +0.10、INT8 +0.02、INT4 **−3.50** pp。它的计算量可以忽略，保持 FP16 或 INT8 即可。

### 6.6 全网 FP16 逐次累加

九个卷积全部在 FP16 中按 k 顺序累加：86.80 %（−0.04 pp，区间 ±0.08）。FP16 累加对基线准确率没有影响。

## 7. 多层组合

计划提醒：多层同时降低精度时，准确率损失不一定等于各层单独损失之和。下面在 val 上验证（fc 都保持 FP16，因为它在 Spatz 上运行）：

| 策略 | Top-1 | 相对 FP16 | 九层单独损失之和 |
|---|---:|---:|---:|
| 九个卷积都 INT8 | 86.72 % | −0.12 pp（±0.27） | −0.20 |
| 九个卷积都 FP8 E4M3 | 80.24 % | −6.60 pp（±0.90） | −6.48 |
| 九个卷积都 INT4 | 59.70 % | −27.14 pp（±1.38） | −28.86 |
| conv_0 INT8，其余 FP8 | 86.08 % | **−0.76 pp**（±0.48） | −1.28 |
| conv_0 INT8，其余 INT4 | 75.44 % | −11.40 pp（±1.11） | −8.76 |

INT4 权重改用每通道 MSE 裁剪（`--weight-clip mse`）时，九卷积 INT4 从 59.70 % 升到 65.64 %，但 conv_0 INT8 + 其余 INT4 反而从 75.44 % 降到 72.08 %。权重 MSE 最小不等于准确率最高，所以默认仍用 max 裁剪。

INT8 和 FP8 大致可加；INT4 去掉 conv_0 后，组合损失比单层之和多 2.6 pp，误差在层间累积。所以敏感度表只能用来排序和剪枝，任何候选组合都要重新评估。之前的 W4A4 实验（所有层 INT4，用顺序校准、偏置修正和权重重建，在完整测试集上 83.41 %）说明，这里的普通 PTQ 在 INT4 上还有很大改进空间。

## 8. 硬件代价表

`python profiling/hardware_cost.py` 生成 [hardware_cost.csv](results/hardware_cost.csv)。每层每种精度给出 MACs、权重字节、输入字节、im2col 后 X 的字节、BitOPs（= MACs × 权重位数 × 激活位数，HAQ 一类方法在没有实测延迟时使用的代价），以及 FP16 已测得的两种周期：allconv 基线中每个卷积节点的完整周期（合计 729,146）和 RedMulE 自身的 GEMM 周期（每 tile 合计 49,922）。

| 九个卷积 + fc 全部为 | 权重字节 | im2col X 字节 | BitOPs 相对 FP16 |
|---|---:|---:|---:|
| FP16 | 154,720 | 989,312 | 1.000 |
| FP8 / INT8 | 77,360 | 494,656 | 0.250 |
| INT4 | 38,680 | 247,328 | 0.0625 |

FP8、INT8、INT4 的周期列留空，状态列写明原因（第 5.3 节）。BitOPs 不等于周期：现在 RedMulE 的 GEMM 只占全网 774,200 周期的约 6 %，其余是 im2col、数据搬运和其他算子。

## 9. 结果文件

| 文件 | 内容 |
|---|---|
| [results/layer_info.csv](results/layer_info.csv)、`.json` | 每层形状、MAC、两种 GEMM 尺寸 |
| [results/layer_sensitivity.csv](results/layer_sensitivity.csv) | 主实验 28 次评估：Top-1、变化量、置信区间、丢失/新增、一致率、KL、用时 |
| [results/layer_sensitivity_ablation.csv](results/layer_sensitivity_ablation.csv) | 消融实验 |
| [results/layer_sensitivity.md](results/layer_sensitivity.md) | 以上两者的宽表 |
| [results/layer_sensitivity.png](results/layer_sensitivity.png)、`.svg` | 主实验图（英文，可直接给导师） |
| [results/layer_sensitivity_meta.json](results/layer_sensitivity_meta.json) | 设置、FP16 基线、每层激活最大值和裁剪值 |
| [results/accuracy.csv](results/accuracy.csv) | 每次评估追加一行（包括组合实验） |
| [results/hardware_cost.csv](results/hardware_cost.csv) | 代价表 |
| [results/magia_fp16_check.json](results/magia_fp16_check.json) | 与 MAGIA 逐图预测的对比 |
| `results/ablation_run.log`、`results/magia_fp16_check.log` | 两次长时间运行的控制台输出 |
| [results/greedy_trajectory.csv](results/greedy_trajectory.csv) | 贪心搜索每一步：移动的层、九层格式、四种相对代价、val Top-1、KL |
| [results/greedy_selected.csv](results/greedy_selected.csv) | 各预算选出的策略及 val / test 结果 |
| [results/greedy_search.md](results/greedy_search.md)、`.png`、`.svg`、`greedy_search_meta.json`、`greedy_run.log` | 贪心搜索的表、图、设置和控制台输出 |
| `configs/searched/*.json` | 贪心和 HAQ 选出的策略，可直接 `evaluate.py --policy` |
| [FP8_DEPLOYMENT_STATUS.md](FP8_DEPLOYMENT_STATUS.md)（及 `.pdf`）、`results/fp8_deployment/` | FP8 部署六个步骤的完成情况与主机端检查结果 |
| [results/haq_summary.csv](results/haq_summary.csv)、[haq_search.md](results/haq_search.md)、`.png`、`.svg`、`haq_search_meta.json`、`haq_run.log` | HAQ 的结果、图、设置和控制台输出 |
| `results/haq/*_episodes.csv` | 每个 episode 的策略、强制降位次数、BitOPs、val Top-1、奖励 |
| [HARDWARE_COST_MODEL.md](HARDWARE_COST_MODEL.md)（及 `.pdf`） | 硬件代价模型的完整说明（第 13 节的独立版本） |
| [results/latency_lut.csv](results/latency_lut.csv) | 延迟查找表：每层 × 格式 × 场景的周期 |
| `results/hw_cost/` | FP16 实测拆分、两次 GVSoC 打点运行、模型参数、整网周期、两张图 |
| `results/greedy_cycles_*`、`configs/searched/greedy_cycles_*.json` | 用周期代价的贪心搜索 |

## 10. 局限与下一步

- 所有结果都是 PTQ + fake quantization，没有微调。INT4 的数字是下限；QAT 或之前 W4A4 实验中的重建方法会改善它们。
- 激活范围在全 FP16 网络上统计。单层实验中前面的层都是 FP16，所以这是准确的；多层组合中，可以改成按层顺序重新校准。
- 逐次舍入累加按 PyTorch `unfold` 的 K 顺序（C_in 在外、kh、kw 在内）进行。MAGIA im2col 的 K 顺序可能不同，舍入误差会稍有差别。乘积在 FP32 中精确，相加后先舍入到 FP32、再舍入到目标格式（与融合乘加的差别极小）。
- 建议的下一步（贪心搜索和 HAQ 已完成，见第 11、12 节）：
  1. 硬件侧：如果要测 FP8 周期，需要在 GVSoC 中让寄存器接口能选中 FP8，并修正 FP8 累加（改为 FP16 累加）及转换的进位问题；INT8/INT4 需要接通整数数据通路。之后再把实测周期填进 `hardware_cost.csv`，并用 `--cost` 换掉 BitOPs 重新搜索。

## 11. 贪心混合精度搜索

`python search/greedy_search.py` 在 val 上对三个场景搜索，共 448 次评估，约 13 分钟。结果在 [greedy_search.md](results/greedy_search.md)，选出的策略在 `configs/searched/`，可以直接用 `evaluate.py --policy` 评估。

**方法。**

1. 九个卷积都从 FP16 开始；fc 保持 FP16。
2. 每一步尝试把某一层降到下一个更便宜的档位（例如 FP16 → FP8/INT8 → W8A4/W4A8 → INT4），每个候选都把**整个当前策略**放到 5,000 张 val 图上评估，所以层间相互作用是实测的，不是相加的。
3. 选"每节省一单位代价、输出 KL 增加最少"的一步。KL 比 Top-1 平滑得多：Top-1 的一张图就是 0.02 pp，相邻两步之间会抖动 ±0.3–0.5 pp。
4. 一直降到所有层都在最便宜档位，得到一条从全 FP16 到最低精度的轨迹。
5. 对每个准确率预算，沿轨迹走到**第一次**超出预算的那一步之前停下，然后把这个策略在 test 上**只评估一次**。

代价：GVSoC 还不能测 FP8/INT 的周期，暂时用 BitOPs（= MACs × 权重位数 × 激活位数）。按这个代价 FP8 与 INT8 一样贵。`--cost` 可以改成权重字节、im2col 激活字节或两者之和。

| 场景 | 可选格式 |
|---|---|
| fp16_fp8 | FP16、FP8 E4M3（RedMulE 已有的格式） |
| int_uniform | FP16、INT8、INT4（权重与激活同位宽） |
| all | FP16、FP8、INT8、W8A4、W4A8、INT4 |

![Greedy search](results/greedy_search.png)

**选出的策略**（16 = FP16，F8 = FP8，I8 = INT8，8/4 = W8A4，I4 = INT4；BitOPs 相对全 FP16；全 FP16 在 val 上为 86.84 %，在 test 上为 87.52 %）：

| 场景 | 预算 | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | BitOPs | val Δ | **test Δ**（95 % 区间） |
|---|---:|---|---|---|---|---|---|---|---|---|---:|---:|---:|
| fp16_fp8 | 0.25 | 16 | 16 | 16 | 16 | 16 | F8 | 16 | F8 | F8 | 0.646 | +0.08 | +0.12（±0.33） |
| fp16_fp8 | 0.5 | 16 | 16 | F8 | F8 | F8 | F8 | F8 | F8 | F8 | 0.418 | −0.44 | −0.06（±0.38） |
| fp16_fp8 | 1, 2 | 16 | F8 | F8 | F8 | F8 | F8 | F8 | F8 | F8 | 0.277 | −0.76 | −0.88（±0.44） |
| int_uniform / all | 0.25 | I8 | I8 | I8 | I8 | I8 | I8 | I8 | I8 | I8 | 0.250 | −0.10 | +0.08（±0.27） |
| int_uniform | 2 | I8 | I8 | I8 | I4 | I8 | I8 | I4 | I4 | I4 | 0.193 | −1.52 | −1.18（±0.61） |
| all | 0.5 | I8 | I8 | I8 | I8 | I8 | 8/4 | 8/4 | I8 | 8/4 | **0.202** | −0.18 | **−0.16**（±0.40） |
| all | 1 | I8 | 8/4 | 8/4 | I4 | 8/4 | 8/4 | I4 | 8/4 | 8/4 | 0.128 | −0.50 | −1.26（±0.55） |
| all | 2 | I8 | 8/4 | 8/4 | I4 | 8/4 | 8/4 | I4 | 8/4 | I4 | 0.116 | −1.92 | −2.12（±0.66） |

int_uniform 在 0.5 和 1 pp 预算下也选全 INT8，表中省略。

**发现。**

1. **全 INT8（BitOPs 1/4）是最稳的点**：test +0.08 pp。两个整数场景的前九步都是把各层降到 INT8，顺序为 conv_8、conv_7、conv_2、conv_6、conv_5、conv_3、conv_4、conv_1、conv_0，与单层敏感度一致：conv_0 最后。
2. **只用 RedMulE 已有的格式**（FP16 + FP8）时，0.5 pp 预算下除 conv_0、conv_1 外七层都可以用 FP8：BitOPs 0.418，test −0.06 pp。再把 conv_1 降到 FP8，test 上会多损失约 0.8 pp。conv_0 必须保留 FP16（降为 FP8 后为 −6.6 pp）。这需要 GVSoC 的 FP8 改成 FP16 累加（第 6.4 节）。
3. **比全 INT8 更低时，降激活比降权重划算**：在全 INT8 上把 conv_5、conv_6、conv_8 的激活降到 4 位（W8A4），BitOPs 降到约 1/5（0.202），test 仅 −0.16 pp。只能用 W4A4 的 int_uniform 路线在 0.19–0.21 BitOPs 时，val 已损失 0.7–1.5 pp。这与第 6.1 节一致：4 位权重贵，4 位激活便宜。
4. **同样 BitOPs 下 INT8 比 FP8 准**：FP8 最多降到 0.277（−0.76 pp val），INT8 在 0.25 时只有 −0.10 pp。只按 BitOPs 计价，FP8 没有优势；FP8 的意义在于 RedMulE 已经支持它、而整数通路还不存在。所以最终选 FP8 还是 INT8，取决于实测周期，而不是 BitOPs。
5. **紧的预算会受 val 噪声影响。** all 场景 1 pp 预算选出的策略在 val 上是 −0.50 pp，在 test 上却是 −1.26 pp。这条轨迹在第 13–19 步之间的 val 下降一直在 −0.50 到 −0.98 pp 之间抖动，而两个各 5,000 张图的估计之差本身就有约 ±0.75 pp 的噪声。论文中应报告 test 上的数字；接近噪声水平（≤ 0.5 pp）的预算，结果应理解为"在噪声范围内无损"，而不是精确值。

**选点规则。** 我最初用的规则是"轨迹上满足预算、代价最低的点"，结果它会挑中偶然偏高的点：all 场景 0.5 pp 预算选到了 BitOPs 0.128（val −0.50），在 test 上是 −1.26 pp。现在改为标准贪心规则，即第一次超出预算就停，这时选中 0.202，test −0.16 pp。不重跑搜索、只重新选点：`python search/greedy_search.py --from-trajectory`（约 15 秒）。

**局限。** BitOPs 只是代理代价；贪心每步只看一层，可能错过需要同时改两层的组合；激活范围仍在全 FP16 网络上统计，没有按层顺序重新校准；没有微调。

## 12. HAQ（DDPG 强化学习搜索）

`python search/haq_search.py` 运行三组搜索，每组 300 个 episode（前 50 个随机），奖励在 val 上计算。每组得到的 val 最好策略只在 test 上评估一次。结果在 [haq_search.md](results/haq_search.md)，逐 episode 记录在 `results/haq/`，策略在 `configs/searched/haq_*.json`。

**与 HAQ 论文相同的部分。**

- 每个 episode 按层顺序走，每层两个动作：先权重位宽，再激活位宽。
- DDPG 输出连续动作 a ∈ [0, 1]，映射到第 i 个允许的位宽：i = min(⌊a·L⌋, L − 1)。
- 状态：层序号、C_in、C_out、核大小、步长、输入尺寸、log 参数量、log MAC、权重/激活标志、上一个动作，按列归一化。
- 若提议的策略超出预算，按 HAQ 的 `_final_action_wall` 逐层轮流降低位宽（先权重、后激活），直到满足预算。
- HAQ 把第一层固定在 8 位；这里 conv_0 固定为 W8A8（fc 不参与搜索，保持 FP16）。
- 奖励 = 0.1 ×（Top-1 − FP16 Top-1），同一 episode 的每一步得到相同奖励；critic 更新时减去奖励的滑动平均。
- DDPG 超参数：actor/critic 为 300-300 的 MLP，学习率 1e-4 / 1e-3，τ = 0.01，折扣 1，batch 64，截断正态探索，σ 从 0.5 起每个 episode 乘 0.99。

**与论文不同的部分。**

- 量化后不微调，奖励是 PTQ 准确率。
- 代价用 BitOPs，而不是实测延迟或能耗。
- 奖励在 5,000 张 val 图上计算，并按策略缓存（动作空间是离散的，重复的策略不再评估）。

**三组搜索。** 预算取第 11 节贪心选点的精确 BitOPs，所以两种方法在相同代价下比较。

| 名称 | 每个量可选的位宽 | 预算（相对 FP16 的 BitOPs） |
|---|---|---|
| int4-8_at_greedy0.5 | 4、8（与 Jack 式 INT 单元一致） | 0.2015（贪心 all 场景 0.5 pp 的选点） |
| int4-8_at_greedy1.0 | 4、8 | 0.1281（贪心 all 场景 1 pp 的选点） |
| int2-8_at_greedy1.0 | 2–8（HAQ 原始空间，RedMulE 无法实现 2/3/5/6/7 位） | 0.1281 |

![HAQ search](results/haq_search.png)

**结果**（单元格为权重位数/激活位数；全 FP16 在 val 上为 86.84 %，在 test 上为 87.52 %）：

| 搜索 | 方法 | c0 | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | BitOPs | val Δ | **test Δ**（95 % 区间） |
|---|---|---|---|---|---|---|---|---|---|---|---:|---:|---:|
| INT4/8，≤ 0.2015 | HAQ | 8/8 | 8/8 | 8/8 | 8/8 | 8/4 | 8/4 | 8/8 | 8/8 | 8/4 | **0.1910** | −0.08 | −0.22（±0.42） |
| | 贪心 | 8/8 | 8/8 | 8/8 | 8/8 | 8/8 | 8/4 | 8/4 | 8/8 | 8/4 | 0.2015 | −0.18 | −0.16（±0.40） |
| INT4/8，≤ 0.1281 | HAQ | 8/8 | 8/4 | 8/4 | 4/4 | 8/4 | 8/4 | 4/4 | 8/4 | 8/4 | 0.1281 | −0.50 | −1.26（±0.55） |
| | 贪心 | （与 HAQ **完全相同**） | | | | | | | | | 0.1281 | −0.50 | −1.26（±0.55） |
| INT2–8，≤ 0.1281 | HAQ | 8/8 | 6/5 | 5/5 | 6/3 | 6/6 | 5/6 | 6/6 | 6/6 | 5/7 | 0.1261 | −0.32 | −0.92（±0.53） |
| | 贪心（INT4/8） | 8/8 | 8/4 | 8/4 | 4/4 | 8/4 | 8/4 | 4/4 | 8/4 | 8/4 | 0.1281 | −0.50 | −1.26（±0.55） |

HAQ 与贪心直接配对比较（同一批图片）：

| 比较 | val 差 | test 差（95 % 区间） | 只有 HAQ 对 / 只有贪心对（test） |
|---|---:|---:|---:|
| INT4/8，≤ 0.2015 | +0.10 | −0.06（±0.47） | 71 / 74 |
| INT2–8 vs 贪心，≤ 0.1281 | +0.18 | +0.34（±0.61） | 129 / 112 |

| 搜索 | episode | 不同策略数 | 最好策略出现于 | 仅随机热身的最好 val | 用时 |
|---|---:|---:|---:|---:|---:|
| INT4/8，≤ 0.2015 | 300 | 109 | 第 79 个 | 86.62 % | 3.1 分钟 |
| INT4/8，≤ 0.1281 | 300 | 100 | 第 119 个 | 84.86 % | 2.5 分钟 |
| INT2–8，≤ 0.1281 | 300 | 232 | 第 162 个 | 83.14 % | 6.4 分钟 |

**发现。**

1. **在 RedMulE 能实现的 INT4/INT8 空间里，HAQ 与贪心结果一致。** 预算 0.1281 时，HAQ 独立找到了与贪心**完全相同**的策略；预算 0.2015 时，HAQ 找到一个更便宜的策略（0.1910，少约 5 % BitOPs），准确率与贪心无显著差别（test 差 −0.06 ± 0.47 pp）。两种方法互相印证：conv_0 保持 8 位，先降激活（W8A4）而不是权重；预算 0.1281 时，只有两个 1×1 捷径卷积（conv_3、conv_6）的权重也降到 4 位。
2. **任意位宽（2–8 位）只带来很小、不显著的改进。** 同样预算下 HAQ 用 5–7 位的组合比贪心多答对 0.34 pp（±0.61，不显著），而且 RedMulE 无法实现 2/3/5/6/7 位。这说明把硬件限制在 4/8 位几乎没有准确率代价，支持 Jack 式 INT4/INT8 单元的设计选择。
3. **DDPG 本身没有收敛到最好的策略。** 图中的点是每个 episode 的策略：智能体后期反复给出的策略明显比找到过的最好策略差（第二组收敛在约 83.0 %，而最好的 86.34 % 只在第 119 个 episode 出现过一次）。所以在这个小网络上，HAQ 的作用主要是"有引导的搜索 + 记住最好的策略"。不过 DDPG 阶段确实比随机热身好：三组的最好 val 分别从 86.62、84.86、83.14 % 提高到 86.76、86.34、86.52 %（两个阶段的评估次数不同，这只是粗略比较）。
4. **同样有 val 噪声问题。** 300 个 episode 中取 val 最好的策略，val 数字偏乐观；以 test 为准，三个 HAQ 策略分别为 −0.22、−1.26、−0.92 pp。

**局限。** 只跑了一个随机种子（2026）；没有微调；代价是 BitOPs；conv_0 固定为 8 位。`--seed`、`--episodes`、`--warmup` 可以调整；不同种子的结果会不同，论文中最好报告几个种子的范围。

## 13. 硬件代价模型（Phase 4：延迟查找表）

完整说明、图和全部表格在 [HARDWARE_COST_MODEL.md](HARDWARE_COST_MODEL.md)（及 PDF）。这里只列结论。

- **测量。** 在 GVSoC 上加打点跑了两次（`hw_cost/`），把 FP16 卷积时间拆开：Spatz im2col 64 %，CV32 的 bias 广播循环 22 %，RedMulE GEMM 7 %，真正的 DMA 3.5 %。只让乘法器更快，整网最多 1.066×。
- **模型和查找表。** `profiling/cycle_model.py` → [results/latency_lut.csv](results/latency_lut.csv)。FP16 为实测；FP8 的 GEMM 按 GVSoC 的计时规则（与 FP16 同速）；整数按 RedMulE 补丁的设计（W8A8 2×、W4A4 4×；W8A4 / W4A8 没有单独的模式，按 W8A8 运行）。
- **整网（九个卷积用同一种格式）。** 激活仍为 FP16、在 Spatz 上转换：所有低精度格式都比 FP16 慢（0.89–0.95×）。激活以低精度存放：INT8 1.15×、FP8 1.12×、INT4 1.08×。只去掉 bias 广播：1.25×；与 INT8 叠加：1.48×。
- **用周期作代价搜索。** 结果几乎就是全 INT8（1.147×，test 不掉点）；按 BitOPs 选出的 W8A4 策略反而更慢（1.066–1.125×）。在这种代价结构下，HAQ 的位宽搜索找不到可行的更优策略。
- **对之前估计的修正。** `jack_redmule_hw/estimate/int8_estimate.py` 和相关文档已改为基于实测拆分（原估算 1.13–1.70× 把 bias 广播循环算成了 DMA，并假设 INT8 为 64 MAC/周期）。
