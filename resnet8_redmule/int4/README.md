# ResNet-8 W4A4 整数参考推理

**当前推荐：优化 W4A4，完整 CIFAR-10 测试集 Top-1 为 83.41%（8,341 / 10,000）。** 原始方案为 50.71%，保留在 `results/` 作为对照。当前模型产物位于 `optimized_reconstruct/`，结果位于 `optimized_results/`。误差来源、优化方法与复现命令见 [优化分析](OPTIMIZATION_CN.md)，入口记录见 [CURRENT_W4A4.json](CURRENT_W4A4.json)。

本实验以现有 FP16 ONNX 的图和参数为起点，对九个 Conv 和末尾 Gemm 的权重及输入激活执行训练后量化（PTQ）。主机参考实现采用 INT4 编码和 INT32 点积累加，用 CIFAR-10 完整测试集评估 Top-1。

用户选定的范围为 W4A4，每个 Conv/Gemm 都使用量化输入，包括第一层图像、残差分支卷积和最后的全连接。权重使用按输出通道的对称缩放，数值范围为 -7 到 7。激活使用逐张量的仿射量化，编码范围为 -8 到 7。激活零点保证实数零有精确的量化编码，卷积的 padding 使用此零点。

对激活 x 和权重 w，计算关系为

```text
qx = clip(round(x / sx) + zx, -8, 7)
qw = clip(round(w / sw), -7, 7)
acc = sum((qx - zx) * qw)               # INT32 累加
y = acc * sx * sw + bias               # 输出恢复到 FP32
```

激活中心化后可能落在 -15 到 15，这来自减零点，原始激活编码仍只有 16 个取值。权重两个有符号四位值打包成一个字节保存，计算时展开到更宽整数容器。NumPy 的乘加在 INT32 中执行。

Bias、BatchNormalization、ReLU、Add、AveragePool 和 Softmax 采用 FP32。网络中间张量在下一次 Conv/Gemm 前重新量化。模型沿用原始 FP16 文件已经舍入过的参数，再将这些参数转为 FP32 以执行非 MAC 操作。结果应标为“W4A4/INT32 MAC + FP32 非 MAC 的主机参考”。

校准固定使用 CIFAR-10 训练集每类最先出现的 100 张，共 1,000 张。优化方案额外使用每类接下来的 100 张，共 1,000 张独立训练验证样本，选择候选方案。测试集全部 10,000 张用于最终准确率统计。量化参数只由训练集确定，并固定用于测试集推理。

当前 RedMulE 的固定 GVSoC 模型只将 GEMM 格式选择映射到 FP16 和 FP8，当前驱动调用使用 FP16。原生 INT4 RedMulE 还需要硬件、驱动和模拟器支持。本目录交付用户选定的主机整数参考路线，其运行时间属于主机参考程序时间。[RedMulE 官方说明](https://github.com/pulp-platform/redmule)

本机固定模型的格式选择证据位于 WSL SDK 的 `gvsoc/pulp/pulp/light_redmule/light_redmule_v2.cpp` 的 `op_foramt_parser()` 函数。该函数接受 FP16 和 FP8，当前未接通的整数辅助函数也未实现本参考程序的 INT32 累加合同。

**已完成的实验结果**

| 推理实现 | 正确数 / 10,000 | Top-1 |
|---|---:|---:|
| 现有 FP16 ONNX / ORT CPU Golden | 8,718 | 87.18% |
| 现有 MAGIA Spatz FP16 | 8,712 | 87.12% |
| 现有 MAGIA RedMulE FP16 | 8,712 | 87.12% |
| 原始 W4A4 / INT32 MAC 主机参考 | 5,071 | 50.71% |
| 优化 W4A4 / INT32 MAC 主机参考 | 8,341 | **83.41%** |

原始训练后量化相对目标端 FP16 的准确率降低 36.41 个百分点：权重按通道 absmax 量化，激活裁剪从观测范围的 0.2 到 1.0 共 41 个比例中选择采样重建均方误差最小的一项。每张校准图片、每个 MAC 输入均匀取最多 256 个元素作为误差样本，同时观测完整激活的极值。选择仅使用训练集。校准完成后重新加载序列化权重和尺度，再评估测试集。

优化方案改为顺序校准实际量化输入、每张最多 2,048 个随机激活采样、按通道偏置修正，以及受 INT4 编码约束的层输出重建。全部十个 MAC 节点保持 W4A4，准确率比原始方案提升 32.70 个百分点，与目标端 FP16 的差距缩小到 3.71 个百分点。Bias 等非 MAC 操作仍使用 FP32。

卷积/全连接共 77,360 个权重，INT4 打包后为 38,680 字节，对应 FP16 权重的 154,720 字节。这个 4 倍存储缩减只计这些权重的有效载荷，尺度、偏置、BatchNorm 参数、NPZ 容器和运行时临时数组另计。Python 参考在执行 MAC 时使用解包后的 INT32 数组。

原始 50.71% 是特定 PTQ 配置的结果；优化后的 83.41% 可作为后续 W4A4 QAT 与硬件接入的参考基线。

**复现原始方案**

在 WSL Ubuntu 中运行，使用已有的 NumPy、ONNX 与 ONNX Runtime 环境。

```bash
source /home/joy/master_thesis/env.sh
cd /mnt/c/Users/17961/Desktop/joy/master_thesis/resnet8_redmule/int4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -u evaluate.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B verify_reference.py
```

evaluate.py 从训练集校准并覆盖本目录 results 中的原始量化实验文件。运行前需有项目中的原始 CIFAR-10 binary 压缩包、官方 ONNX，以及 FP16 逐图预测 CSV。优化方案的完整复现命令见 [优化分析](OPTIMIZATION_CN.md#复现与使用)。

**产物和验证**

- reference.py 提供图解释器、INT4 量化/打包、INT32 点积、导出与加载。
- evaluate.py 负责校准、完整测试集推理和三方 FP16 基线对照。
- results/calibration.json 保存十个 MAC 节点的量化尺度、零点、裁剪选择及全部校准图片索引。
- results/weights_int4.npz 保存各层打包权重和每输出通道尺度。
- results/outputs.npz 保存 10,000 张图片的 W4A4 最终分数、真实标签与索引。
- results/predictions.csv 保存逐图真实标签和四种实现的预测。
- results/accuracy.json 保存准确率、分类一致数、每类正确数和参考运行环境。
- results/verification.json 记录独立验证结果。
- optimize.py 在训练集上进行顺序校准、偏置修正和整数权重重建，并评估独立训练验证集。
- evaluate_optimized.py 通过验证集选择候选，保存选择哈希，再评估完整测试集。
- optimized_reconstruct/ 保存最终打包 INT4 权重、尺度、偏置修正及激活参数。
- optimized_results/ 保存最终准确率、逐图预测、输出、选择依据和审计记录。
- diagnose.py 与 diagnostics/layers.json 提供独立训练样本上的逐层误差分析。
- audit_results.py 复核保存的结果、数据划分、位宽约束和产物哈希。

验证覆盖有符号四位打包的全部编码与奇数长度、仿射零点、带 padding/stride 的整数卷积与显式标量循环、实际量化第一层输出与标量计算。另取训练集前 8 张，对照同一 FP16 参数提升到 FP32 的 ORT 图和未量化解释器，最大输出绝对误差为 1.3411e-7，八张的预测均一致。全部十个 MAC 节点使用 INT32 累加，并按 K×15×7 检查理论累加上界。
