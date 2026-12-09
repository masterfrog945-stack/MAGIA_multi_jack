# ResNet-8 W4A4 量化误差分析与优化

## 实测结论

在 CIFAR-10 全部 10,000 张测试图片上，W4A4 Top-1 从 **50.71% 提升到 83.41%**，增加 **32.70 个百分点**。相比现有 MAGIA FP16 的 87.12%，还差 3.71 个百分点。

| 实现 | 正确数 / 10,000 | Top-1 |
|---|---:|---:|
| FP16 ONNX / ORT Golden | 8,718 | 87.18% |
| MAGIA Spatz FP16 | 8,712 | 87.12% |
| MAGIA RedMulE FP16 | 8,712 | 87.12% |
| 原始 W4A4 PTQ | 5,071 | 50.71% |
| 优化 W4A4 PTQ | 8,341 | **83.41%** |

本次 W4A4 使用主机 NumPy 整数参考后端。九个卷积与最后的全连接共十个 MAC 节点全部保留 W4A4，包括首层、残差分支和末层。输入激活编码为 [-8,7]，权重为对称 [-7,7]，两个编码打包为一个字节，计算时解包并使用 INT32 累加。Bias、缩放、BN、残差 Add、ReLU、池化和 Softmax 仍使用 FP32。这与原始 W4A4 实验的精度边界一致。

FP32 teacher 使用同一个 FP16 ONNX 文件中的已舍入参数，提升到 FP32 进行计算；其完整测试准确率为 87.17%。这个 teacher 与 FP16 ORT Golden 的运算精度不同。

## 为什么原来下降这么多

### 1. 首层权重量化带来明显的系统性偏移

原方案按输出通道取最大绝对权重，设置 `scale=max(abs(w))/7`，逐元素就近舍入。它保证编码落在 INT4 范围，但没有直接控制卷积输出误差。

例如，输入像素保持官方预处理的 0～255 数值范围，均值不为零。如果某个输出通道的权重舍入误差之和不为零，那么卷积输出就可能整体偏高或偏低：

```text
y = xW + b
量化误差 ≈ x·ΔW + Δx·W + Δx·ΔW
平均输出偏移 ≈ E[x]·ΔW + 其余项
```

在训练集中独立留出的 250 张平衡样本上，首层仅量化权重的局部相对平方误差为 **0.0850**，仅量化激活为 **0.00985**；同时量化为 **0.09495**。首层总输出误差中，按输出通道计算的均值偏移占 **67.8%**。因此，该模型的首层权重舍入与输出偏移是可测量的重要误差来源。

这里的相对平方误差定义为 `sum((y_quant-y_teacher)^2)/sum(y_teacher^2)`，下文简称 NMSE。局部权重/激活消融固定使用同一个 teacher 输入，以 FP32 乘加比较反量化后的值，服务于误差归因；实际网络准确率来自 INT32 MAC 实现。

### 2. 各层误差沿网络传播，原校准没有适配实际量化输入

原方案从浮点网络收集所有激活范围。真正运行 W4A4 时，后层收到的是前层已经引入误差的输出，其分布和浮点校准数据不同。残差路径和固定 BN 参数继续传递这些差异。

实测最后一个卷积 node 22 在固定 teacher 输入下，单独量化这一层的 NMSE 为 **0.0206**；整网量化后该层的输出 NMSE 为 **0.4323**。两者差距表明，前面各层的误差传播是主要问题之一，不能只优化每层权重本身的舍入距离。

### 3. 低裁剪率不等于低量化误差

诊断样本上，各层原方案真正超出编码范围的输入比例为 **0～0.325%**。这里统计的是舍入后超出 [-8,7] 的值，不把大量正常的零值误算为饱和。因此，“大量激活被截断”缺少证据支持。

即使没有截断，4-bit 也只有 16 个编码；例如首层原方案在 0～255 上的步长约为 17。范围内的舍入误差、权重误差与通道均值偏移仍然存在。优化不能只把裁剪范围放大。

这些诊断在最终模型选定后生成，只解释已有模型，没有据此再次调参。原先打包、零点、padding 和整数卷积检查通过，未发现这些实现环节造成准确率下降的证据。

## 具体优化

1. **顺序校准实际量化输入。** 从前向后处理十个 MAC 节点。校准当前层时，前面的层已经使用新的量化参数，因此收集到的是部署时实际会出现的输入分布。每张图片随机采样最多 2,048 个激活值，固定随机种子；原方案为每张最多 256 个等间隔值。仍通过训练数据的重建 MSE 搜索裁剪范围。
2. **补偿通道输出均值偏移。** 对照相同校准图片的 teacher 输出，为每个输出通道拟合 bias 修正项，并随权重产物保存。Bias 在原参考方案中就使用 FP32，此处不改变权重和激活位宽。
3. **让 INT4 权重优化卷积输出。** 以 teacher 的层输出为目标，先通过带正则的最小二乘得到权重候选，再执行四轮受限整数坐标更新和每通道尺度更新。权重编码始终限制在 [-7,7]。优化目标考虑输入协方差，能够区分“权重数值差一点”与“这点差异会严重影响输出”。

对去均值后的校准矩阵 `X` 和 teacher 输出 `Y`，重建近似求解：

```text
min ||X·(Q·s)^T - Y||²/N + λ ||Q·s - W_original||²
Q 中每个值必须是 [-7,7] 内的整数
b_new = mean(Y_original) - mean(X_original)·(Q·s)^T
λ = 0.01 × max(trace(X^T X/N)/K, 1e-8)
```

这是本项目的逐层输出重建 PTQ 实现，没有使用分类标签反向传播，也没有进行 QAT。量化后参数会变化，因此优化后的 INT4 权重必须与对应尺度、激活范围和 bias 修正一起加载。

输出重建和偏置校正有相关研究依据，可参见 [BRECQ](https://arxiv.org/abs/2102.05426) 与 [Data-Free Quantization](https://arxiv.org/abs/1906.04721)。本项目采用自己的逐层求解实现，没有复现这两篇论文的完整方法。

## 实验划分与选择过程

- 校准集：CIFAR-10 训练集每类最先出现的 100 张，共 1,000 张。
- 验证集：训练集每类接下来的 100 张，共 1,000 张，与校准集无交集。
- 测试集：官方全部 10,000 张，在候选方案选定后评估。

| 方案 | 独立训练验证集正确数 / 1,000 | 验证 Top-1 |
|---|---:|---:|
| 原始 W4A4 | 534 | 53.4% |
| 顺序校准 + 权重 MSE 裁剪 + bias 修正 | 837 | 83.7% |
| 顺序校准 + 整数权重输出重建 + bias 修正 | **886** | **88.6%** |
| FP32 teacher，供参考 | 920 | 92.0% |

根据验证集选择第三行，再得到完整测试集 83.41%。验证集属于训练 split，其准确率不能与官方测试准确率混用。这里比较的是两组联合改进，不能将每项改动单独归因为某个准确率增益。

逐层诊断使用上述验证集每类前 25 张，共 250 张。所有层的输出误差均下降：

| MAC 节点 | 原 W4A4 输出 NMSE | 优化后输出 NMSE |
|---:|---:|---:|
| 0 | 0.0950 | 0.0121 |
| 3 | 0.0681 | 0.0252 |
| 6 | 0.1948 | 0.0722 |
| 10 | 0.1239 | 0.0431 |
| 11 | 0.1551 | 0.0491 |
| 14 | 0.1757 | 0.0498 |
| 18 | 0.0911 | 0.0241 |
| 19 | 0.1552 | 0.0392 |
| 22 | 0.4323 | 0.1150 |
| 28 | 0.1775 | 0.0222 |

## 复现与使用

在已有 WSL 环境中运行：

```bash
source /home/joy/master_thesis/env.sh
cd /mnt/c/Users/17961/Desktop/joy/master_thesis/resnet8_redmule/int4
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

# 训练集校准与验证；覆盖对应候选目录，不修改原 results。
python -B -u optimize.py --method bias --output optimized_bias
python -B -u optimize.py --method reconstruct --regularization 0.01 --output optimized_reconstruct

# 依据训练验证集选择产物，随后评估全部 10,000 张测试图片。
python -B -u evaluate_optimized.py
python -B verify_reference.py --artifact optimized_reconstruct

# 诊断及保存产物的独立核验。
python -B -u diagnose.py
python -B audit_results.py
```

已生成的模型可直接加载：

```python
from reference import ResNet8
from optimize import MODEL, HERE

model = ResNet8(MODEL)
model.load_quantization(HERE / "optimized_reconstruct")
# images: float32, NCHW, [N,3,32,32]，官方 0～255 图像输入。
scores = model.forward(images, quantized=True)
prediction = scores.argmax(axis=1)
```

`optimized_reconstruct/weights_int4.npz` 保存打包权重、每通道尺度和 `node_*_bias_correction`；`calibration.json` 保存激活参数与数据索引。二者必须配套使用，计算图和原始 BN 等参数来自固定 ONNX。

完整结果位于 `optimized_results/accuracy.json`、`predictions.csv`、`outputs.npz`；选择记录为 `selection.json`；逐层证据为 `diagnostics/layers.json`。`audit_results.py` 核验逐图预测、真实数据标签、权重位宽、候选验证分数和哈希，并生成 `audit.json` 与 `manifest.json`。

验证还覆盖：INT4 编码打包与解包、零点、padding/stride 的标量整数卷积对照、实际首层含 bias 修正的标量对照、量化产物导出再加载逐元素一致，以及同一实例切换回原模型时清除旧修正。浮点解释器在 8 张训练图片上与对应 FP32 ORT 图的最大输出差为 1.3411e-7。

原始 `results/` 的 50.71% 结果及其历史 manifest 保留。历史 manifest 中源码哈希对应首次实验时的版本；本次源码和优化产物哈希记录在新的 `optimized_results/manifest.json`。

## 当前边界

77,360 个 Conv/Gemm 权重的 INT4 有效载荷仍为 38,680 字节；尺度、bias 修正、BN 和容器开销另计。当前结果没有提供原生 INT4 Spatz/RedMulE 周期；本地已固定的 RedMulE 驱动与 GVSoC 路径尚未接通这套 INT4/INT32 运算。

如果继续追求更接近 FP16 的准确率，下一步可以保留本方案作为初始化，在独立训练流程中进行 W4A4 QAT，并使用训练验证集选择模型。硬件接入则应先让 INT4 GEMM 与本参考逐元素对齐，再逐层和整网对齐。
