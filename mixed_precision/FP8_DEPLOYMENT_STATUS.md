# FP8（E4M3）部署到 MAGIA / RedMulE：六个步骤的完成情况

2026-11-30 · 对应代码 [profiling/fp8_deployment_check.py](profiling/fp8_deployment_check.py) · 结果 [results/fp8_deployment/](results/fp8_deployment/)

## 结论

**六个步骤都没有在 MAGIA / GVSoC 上执行过。** 目前不是"还没来得及做"，而是现有代码做不到：

- 固定版本的 SDK 只会把 RedMulE 配置成 FP16；
- GVSoC 的寄存器接口选不到 FP8；
- 即使选到，模型里的 FP8 GEMM 也在 FP8 中累加，转换函数还有进位错误。

我做的是**主机端（Python）检查**：对真实的 ResNet-8 权重和激活执行每一步会发生的转换，量化误差和准确率影响，并用仿真的 GEMM 与精确参考逐元素比较。这些结果说明 FP8 本身可用（前提是 FP16 累加），也说明了在 MAGIA 上真正完成六步之前必须先修改什么。

| 工作 | 具体内容 | MAGIA / GVSoC 上 | 主机端结果 |
|---|---|---|---|
| Input Conversion | 输入矩阵转为 FP8 编码 | 未做 | conv_0 有 4.2 % 的像素 > 240，被饱和到 240；其余层没有饱和，平均相对误差 2.3–2.5 % |
| Weight Conversion | 权重转为 FP8 | 未做（码字文件已生成，未接入 SDK） | 76,720 个权重全部可编码，编码→解码逐位一致；153,440 → 76,720 字节；无饱和；16.2 % 成为非规格化数，1.1 % 变为 0 |
| Buffer Allocation | 重新计算内存大小 | 未做 | 每个 tile 的 RedMulE 操作数最大 94,208 B（FP16）→ 48,128 B（FP8 输入、FP16 输出） |
| Accelerator Configuration | 修改 RedMulE 精度配置 | **未做，现有代码无法完成** | SDK 固定写 ARITH = 0x480（FP16）；寄存器接口收到其他值会 fatal |
| Output Conversion | 按后续计算要求转换输出 | 未做 | FP8 → FP16 转换无损；输出存成 FP8 时准确率变化不超过 0.16 pp，但 conv_0 有 0.65 % 的输出 > 240 被饱和 |
| Golden Verification | 与软件参考逐元素比较 | **未做**（GVSoC 上跑不了 FP8） | 主机仿真：FP8 输入 + FP16 累加的误差与现有 FP16 基线相同水平；GVSoC 原样的 FP8 累加相对误差 26–78 %，并出现 5 个 Inf |

FP8 格式统一为 IEEE 风格 E4M3（bias 7，最大 240，有 Inf/NaN，最近偶数舍入，溢出时饱和）。这是 GVSoC `fp8e4m3_to_float` 解码的格式。所有结果都直接转换、不加 scale。

## 1. Input Conversion（输入转换）

在 5,000 张 val 图片上，把九个卷积的 FP16 输入全部转成 FP8，统计如下（[inputs.csv](results/fp8_deployment/inputs.csv)）：

| 层 | 最大输入 | > 240 被饱和 | 非规格化（占非零值） | 变为 0（占非零值） | 平均相对误差 |
|---|---:|---:|---:|---:|---:|
| conv_0（图像像素） | 255 | **4.21 %** | 0 | 0 | 2.25 % |
| conv_1 | 10.3 | 0 | 1.18 % | 0.079 % | 2.43 % |
| conv_2 | 17.6 | 0 | 1.16 % | 0.074 % | 2.42 % |
| conv_3、conv_4（同一输入） | 16.9 | 0 | 0.70 % | 0.051 % | 2.35 % |
| conv_5 | 13.8 | 0 | 1.13 % | 0.080 % | 2.42 % |
| conv_6、conv_7（同一输入） | 15.7 | 0 | 0.52 % | 0.038 % | 2.33 % |
| conv_8 | 8.1 | 0 | 1.68 % | 0.117 % | 2.50 % |

- conv_0 的输入是 0–255 的像素。E4M3 最大值是 240，所以 241–255 会饱和（最大误差 5.9 %），而且 128–240 之间的步长是 16。这是 conv_0 在 FP8 下损失 5.2 pp 的原因之一（另一半来自权重，见主 README 第 6.1 节）。像素本身就是 8 位整数，用 INT8 表示是无损的。
- 其他层的激活最大只有 8–18，远低于 240，3 位尾数带来约 2.4 % 的平均相对误差。

## 2. Weight Conversion（权重转换）

九个卷积的权重按 RedMulE 的 A 矩阵形状（C_out × C_in·kh·kw，K 的顺序为 C、kh、kw）转成 FP8 码字，保存在 [weights_fp8_e4m3.npz](results/fp8_deployment/weights_fp8_e4m3.npz)。每个码字解码后都与舍入结果逐位一致（[weights.csv](results/fp8_deployment/weights.csv)）。

| 层 | 形状 | 最大 \|w\| | 非规格化 | 变为 0 | 平均相对误差 | FP16 → FP8 字节 |
|---|---|---:|---:|---:|---:|---:|
| conv_0 | 16×27 | 0.908 | 14 | 0 | 2.48 % | 864 → 432 |
| conv_1 | 16×144 | 0.677 | 196 | 14 | 3.56 % | 4,608 → 2,304 |
| conv_2 | 16×144 | 0.541 | 221 | 25 | 4.08 % | 4,608 → 2,304 |
| conv_3 | 32×16 | 0.595 | 46 | 1 | 2.75 % | 1,024 → 512 |
| conv_4 | 32×144 | 0.483 | 574 | 30 | 3.81 % | 9,216 → 4,608 |
| conv_5 | 32×288 | 0.415 | 1,282 | 88 | 4.24 % | 18,432 → 9,216 |
| conv_6 | 64×32 | 0.692 | 204 | 14 | 3.78 % | 4,096 → 2,048 |
| conv_7 | 64×288 | 0.323 | 2,907 | 189 | 4.52 % | 36,864 → 18,432 |
| conv_8 | 64×576 | 0.273 | 6,971 | 475 | 5.05 % | 73,728 → 36,864 |
| 合计 | | | 12,415（16.2 %） | 836（1.1 %） | | 153,440 → 76,720 |

权重都小于 1，没有饱和，但越深的层权重越小，落进非规格化区（< 2⁻⁶）的越多：conv_8 有 19 %。乘一个 2 的幂（例如 ×128）再转换就能避免这一点，这个 scale 可以合并进后面的 BN。主 README 第 6.3 节测过：加这个 scale 对准确率几乎没有影响，所以不是必须的。

**注意：** 文件里 K 的顺序是 PyTorch/ONNX 的 (C, kh, kw)。部署时必须按 MAGIA allconv 的 im2col 顺序重新排列，并像 FP16 那样把 K 补齐。

## 3. Buffer Allocation（缓冲区大小）

按现有 allconv 每个 tile 的 RedMulE 任务尺寸（A = M×K 权重，B = K×N 的 im2col 输入，Z = M×N 输出；K 补齐到 16 的倍数，每块按 32 字节对齐）计算（[buffers.csv](results/fp8_deployment/buffers.csv)）：

| 层 | M×K×N（每 tile） | FP16 | FP8 输入、FP16 输出 | FP8 输入、FP8 输出 |
|---|---|---:|---:|---:|
| conv_0 | 16×32×256 | 25,600 | 16,896 | 12,800 |
| conv_1、conv_2 | 16×144×256 | 86,528 | 47,360 | 43,264 |
| conv_3 | 32×16×64 | 7,168 | 5,632 | 3,584 |
| conv_4 | 32×144×64 | 31,744 | 17,920 | 15,872 |
| conv_5 | 32×288×64 | 59,392 | 31,744 | 29,696 |
| conv_6 | 64×32×16 | 7,168 | 4,608 | 3,584 |
| conv_7 | 64×288×16 | 48,128 | 25,088 | 24,064 |
| conv_8 | 64×576×16 | **94,208** | **48,128** | 47,104 |

单位为字节。最大需求从 94,208 B 降到 48,128 B（−49 %）。这里只算 RedMulE 的三个操作数，不含 bias、im2col 的中间缓冲和其他算子的 L1 空间。FP8 时 K 是否需要补齐到 32 的倍数（GVSoC 中每次取数的元素个数 = 带宽 / 元素字节数，会翻倍）还需要核实。若需要，K = 144 的 conv_1、conv_2、conv_4 要补到 160（A、B 各多 11 %），conv_3 的 16 要补到 32，其余层的 K（32、288、576）不变；最大需求仍由 conv_8 决定，不受影响。

## 4. Accelerator Configuration（RedMulE 精度配置）

**没有做，现有 SDK 和 GVSoC 也无法完成。** 证据（WSL 中 `~/master_thesis/magia-sdk-resnet8`，SDK `20bb60c2`、GVSoC `b64a8405`，与基线相同，未修改）：

1. SDK `targets/magia/include/utils/redmule_isa_utils.h:110`：`arith_reg = (0b001 << 10) | (0b001 << 7)`，即 0x480，只有 FP16。
2. GVSoC `light_redmule_v2.cpp` 第 1365、1479 行：ARITH 寄存器被映射为 `op_foramt_parser((value == 0x480) ? 9 : 0)`。0x480 选 FP16；其他任何值得到 0，在第 1082 行的 `op_foramt_parser` 中触发 fatal。
3. 第 1446 行：MCFG1 中的输入/输出格式字段只在两者都为 1（FP16）时才生效。
4. FP8 只能通过 XIF 指令路径选中（第 1129–1130 行，`arg_d = 8`，`elem_size` 变为 1）。按上下文寄存器的路径不更新 `elem_size`。

要在 MAGIA 上配置 FP8，需要二选一：改用 XIF 指令路径下发任务；或修改 GVSoC 的寄存器解码，让 ARITH/MCFG1 能选中 FP8，并按上下文设置 `elem_size`。

## 5. Output Conversion（输出转换）

- **FP8 → FP16 是无损的**：E4M3 的全部有限值都能用 FP16 精确表示（逐个检查了 256 个码字）。所以只要 RedMulE 输出 FP16，后面在 Spatz 上的 bias、BN、ReLU 不受影响。
- **如果输出也存成 FP8**（FP8 输入、FP32 累加、结果舍入到 FP8 后再加 bias），在 5,000 张 val 图上逐层测得（[outputs.csv](results/fp8_deployment/outputs.csv)）：

| 层 | 输出 FP16 | 输出 FP8 | 输出 > 240 被饱和 |
|---|---:|---:|---:|
| conv_0 | −5.18 pp | −5.30 pp | **0.65 %** |
| conv_1 | −0.36 | −0.52 | 0 |
| conv_2 | −0.12 | +0.02 | 0 |
| conv_3 | −0.10 | −0.08 | 0 |
| conv_4 | −0.52 | −0.42 | 0 |
| conv_5 | +0.08 | +0.12 | 0 |
| conv_6 | −0.02 | +0.04 | 0 |
| conv_7 | 0.00 | −0.04 | 0 |
| conv_8 | −0.26 | −0.14 | 0 |

差别都在 ±0.16 pp 以内，属于噪声（95 % 区间约 ±0.2–0.8 pp）。只有 conv_0 的输出会超过 240，因此若输出用 FP8，conv_0 需要 FP16 输出或一个 2 的幂 scale。**FP8 输出只能在"先用宽累加器求和、最后舍入一次"时使用；当前 GVSoC 每一步都舍入到 FP8，那是另一回事（见下一节）。**

## 6. Golden Verification（逐元素比较）

**GVSoC 上没有做**，因为 FP8 任务提交不上去。主机端做了同样性质的比较：取 CIFAR-10 测试集第 0 张图（MAGIA cifar-0 回放用的同一张），对九个卷积分别用不同方式计算 GEMM，与"同样的舍入后操作数、在 float64 中精确求和"的参考逐元素比较（[golden.csv](results/fp8_deployment/golden.csv)）：

| 计算方式 | 相对 L2 误差（九层范围） | 超过 120 FP16 ULP 的元素 | 非有限值 |
|---|---:|---:|---:|
| FP16 输入、FP16 累加（**现有 FP16 基线**） | 0.05–0.19 % | 0.12–1.27 % | 0 |
| FP8 输入、FP16 累加（RedMulE 的设计） | 0.04–0.17 % | 0.11–0.66 % | 0 |
| FP8 输入、FP8 累加、正确舍入 | 5.9–20.6 % | 30–72 % | 0 |
| FP8 输入、FP8 累加、GVSoC 原样 | **25.7–77.9 %** | **52–96 %** | **5**（conv_0） |

- 120 ULP 是 SDK 检查最终输出时用的容差；这里用在中间的 GEMM 输出上，参考值接近 0 的元素（正负抵消）会显得很严格。所以第一行给出了现有 FP16 基线作对照：FP8 + FP16 累加与它在同一水平，**可以通过同样标准的检查**。
- FP8 累加即使舍入正确也有 6–21 % 的误差；GVSoC 的实现再加上进位错误和 Inf，conv_0 的 5 个输出变成了无穷大。
- 累加按 K 顺序 (C, kh, kw) 逐项进行，与 MAGIA im2col 的实际顺序可能不同，误差数值会稍有变化，但量级不会变。

## 在 MAGIA 上真正完成这六步，需要做什么

1. **GVSoC：** 让 FP8 能被选中（第 4 节）；FP8 任务改为 FP16（或更宽）累加、输出 FP16；修正 `float_to_fp8e4m3` 的进位、舍入和溢出处理。
2. **SDK / kernel：** 在 allconv 中加入 FP8 分支，按第 3 节的大小分配 L1；权重离线转换（可直接用 `weights_fp8_e4m3.npz`，但要按 im2col 的 K 顺序重排）；输入在 im2col 阶段由 Spatz 转成 FP8；conv_0 保持 FP16 或改用 INT8。
3. **Golden：** 用本脚本同样的方法生成每层的参考输出，与 GVSoC 的输出逐元素比较；容差参照第 6 节第一行的 FP16 基线水平。

考虑到 11 月 24 日会议定下的优先级（先做多精度 RedMulE 的整数单元），以及 ResNet-8 上 INT8 在每一层都不比 FP8 差，FP8 部署可以排在整数通路之后。

## 复现

在 `mixed_precision` 目录下运行（约 70 秒）：

```powershell
.\.venv\Scripts\python.exe profiling\fp8_deployment_check.py
```

| 文件 | 内容 |
|---|---|
| [results/fp8_deployment/summary.json](results/fp8_deployment/summary.json) | 汇总 |
| [inputs.csv](results/fp8_deployment/inputs.csv)、[weights.csv](results/fp8_deployment/weights.csv) | 第 1、2 步的转换统计 |
| [weights_fp8_e4m3.npz](results/fp8_deployment/weights_fp8_e4m3.npz) | 九个卷积权重的 FP8 码字（uint8，C_out × K） |
| [buffers.csv](results/fp8_deployment/buffers.csv) | 第 3 步，每 tile 字节数 |
| [outputs.csv](results/fp8_deployment/outputs.csv) | 第 5 步，输出存 FP8 的准确率影响 |
| [golden.csv](results/fp8_deployment/golden.csv) | 第 6 步，逐元素误差 |
