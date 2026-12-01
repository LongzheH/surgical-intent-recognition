# SurgIntent · 基于六维力的骨科手术医生操作意图识别

**Force-based surgeon intention recognition and intent-driven control for robot-assisted orthopedic surgery** · [English](README_EN.md)

![CI](https://img.shields.io/badge/tests-48%20passed-brightgreen) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c) ![License](https://img.shields.io/badge/license-MIT-lightgrey)

医生握住机械臂末端手柄拖动器械，系统根据手柄处六维力/力矩时序信号（1 kHz）实时识别操作意图：
停止、X±、Y±、Z±（进钻/退钻）。识别结果经过物理引导的再分类，驱动 Diana 7 Med 机械臂随动，或沿规划路径做力驱动轨迹跟随。

本项目提出 **DualBranch-Fusion**：以物理先验特征为输入、双分支时序建模、门控融合的多任务网络，同时输出操作意图与下一时刻交互力。

<p align="center"><img src="docs/figures/realtime_demo.png" width="760"><br>
<sub>离线闭环回放（真实 Z- 录制 → 流式意图识别 → 模拟机械臂）：力在越过 0.5 N 标注阈值之前，模型就已识别出"进钻"；松手后立即停止。</sub></p>

## 亮点

| | |
|---|---|
| 🧠 **DualBranch-Fusion（主模型）** | 物理先验特征 + 因果卷积 Stem + Bi-LSTM 时序分支 + LSTM/Transformer 全局分支 + 门控融合，以不确定性加权的多任务损失同时学习意图分类与交互力预测；5 折交叉验证 **Macro-F1 96.81%，准确率 97.28%**，相对规则法 **+8.4 pp**（5/5 折，p = 0.001）；原始输入下在 8 种方法中最好 |
| 🧭 **物理先验输入表示** | 把力方向、对数力幅和"主导轴 + 0.5 N"规则先验作为网络输入，网络只需学习规则什么时候会判错（真实手力存在跨轴耦合）。这一表示与具体网络无关，对 6 种深度模型都有效（Macro-F1 +0.9 到 +1.9 pp），动作起止阶段的准确率从约 70% 提高到约 90% |
| 📊 **严格评估** | 两个采集会话合并、按整条录制划分的 5 折交叉验证（[协议说明](#评估协议5-折录制级交叉验证)）；规则法与 5 种深度基线使用同一协议，报告均值 ± 标准差与逐折配对检验；模型选择只使用从训练部分划出的验证录制 |
| ⏱️ **提前预测** | 预测 50 / 100 / 200 ms 之后的意图，深度模型比规则法高 7.5–8.6 个百分点 |
| 🤖 **完整系统** | 传感器协议解析、与离线推理逐位一致的流式预测器、物理引导再分类、故障安全的随动控制、B 样条力驱动轨迹跟随；`MockRobot` 让整套系统无需硬件即可运行；48 项单元测试与 CI |

## 模型架构

<p align="center"><img src="docs/figures/architecture.png" width="940"></p>

**① 物理先验特征**：在原始六维信号 $`\mathbf{x}_t`$ 之外，再计算三类特征，共 17 维：

```math
\mathbf{u}=\frac{\mathbf{F}}{\sqrt{\lVert\mathbf{F}\rVert^{2}+\varepsilon^{2}}},\qquad
m=\log\left(1+\lVert\mathbf{F}\rVert\right),\qquad
\mathbf{r}=\mathrm{onehot}(r_t)
```

其中 $`\mathbf{u}`$ 是平滑的施力方向，$`m`$ 是对数力幅，$`r_t`$ 是规则先验：受力最大的轴及其方向，若三个力分量都小于 0.5 N 则为 STOP。

**② 共享 Stem**：线性投影 → 因果卷积（卷积核 5，残差 + LayerNorm）→ 正弦位置编码。

**③ 双分支**：时序分支用 Bi-LSTM 捕捉双向局部动态，得到 $`\mathbf{z}_t`$；全局分支用 LSTM + 2 层 Transformer + 注意力池化建模长程依赖与力的演化趋势，得到 $`\mathbf{z}_g`$。

**④ 门控融合 + 分类头**：按样本自适应地混合两个分支，再输出 7 类意图：

```math
\mathbf{a}=\sigma\left(W\,[\mathbf{z}_t;\mathbf{z}_g]\right),\qquad
\mathbf{z}=\mathbf{a}\odot\mathbf{z}_t+(1-\mathbf{a})\odot\mathbf{z}_g
```

**⑤ 回归头（辅助任务）**：预测下一时刻六维力的增量，再与最后一帧相加（残差连接）。

**⑥ 训练目标**：不确定性加权多任务损失，$`s_c`$、$`s_r`$ 为可学习参数，用于自动平衡分类与回归两个任务：

```math
\mathcal{L}=e^{-s_c}\,\mathcal{L}_{\mathrm{CE}}+s_c+\frac{1}{2}\left(e^{-s_r}\,\mathcal{L}_{\mathrm{SmoothL1}}+s_r\right)
```

**为什么要加规则先验**：STOP 与动作起止边界由 0.5 N 阈值定义，而方向标签反映的是操作者的真实意图，与受力最大的轴并不总是一致。
把规则的判断直接告诉网络后，网络不必从数据中拟合阈值边界，只需要学习规则在跨轴耦合时的修正。

## 主要结果

### 评估协议：5 折录制级交叉验证

数据共 102 条拖动录制，来自两次采集，每条录制是一次连续的拖动操作（数千帧）。评估方式如下：

1. **按录制划分**：把 102 条录制分成 5 份（每份约 20 条），每份中两次采集、6 个方向的录制比例都与总体保持一致。
2. **轮流测试**：每次用其中 4 份训练、剩下 1 份测试，共进行 5 次，使每条录制都恰好被测试一次。
3. **汇总**：表中给出 5 次测试结果的均值 ± 标准差；"更好的次数"统计的是 5 次测试中有几次 DualBranch-Fusion 更好，并给出配对 t 检验的 p 值。

以整条录制为单位划分，而不是随机打乱窗口，是为了避免同一条录制中高度相似的相邻窗口同时出现在训练集和测试集，导致结果虚高。早停和模型选择使用从训练部分再划出的验证录制，测试那 1 份不参与任何调参。

### 1. 基准对比

<p align="center"><img src="docs/figures/benchmark.png" width="820"></p>

所有深度模型都使用相同的物理先验特征和训练协议，因此差异只来自网络结构。

| 方法 | 参数量 | Acc (%) | Macro-F1 (%) | 过渡区 Acc (%) | DualBranch-Fusion 更好的次数（5 次中）、差值、p 值 |
|---|---|---|---|---|---|
| 规则法（主导轴，0.5 N） | 0 | 92.13 ± 1.67 | 88.38 ± 1.85 | 88.03 | 5/5，+8.44 pp，p = 0.001 |
| MLP | 274 k | 97.13 ± 1.64 | 96.74 ± 1.77 | 88.30 | 4/5，+0.07 |
| TCN | 96 k | 97.20 ± 1.54 | 96.76 ± 1.74 | 88.40 | 3/5，+0.05 |
| LSTM | 226 k | 96.87 ± 1.68 | 96.43 ± 1.85 | 84.33 | 5/5，+0.38，p = 0.04 |
| Bi-LSTM | 220 k | 96.86 ± 1.78 | 96.41 ± 1.93 | 85.17 | 5/5，+0.40 |
| Transformer | 417 k | 97.14 ± 1.64 | 96.72 ± 1.79 | 89.33 | 3/5，+0.09 |
| **DualBranch-Fusion** | 764 k | **97.28 ± 1.45** | **96.81 ± 1.69** | **89.63** | – |

* **学习方法明显优于规则法**：Macro-F1 高 8.4 pp，5 次测试全部更好。规则法在 Y- 上的召回率只有 38.9%（操作者推 Y- 时往往伴随更大的 +Fz），学习方法达到 99%。
* DualBranch-Fusion 的均值最高、方差最小，并且是唯一同时提供意图识别、交互力预测和完整消融验证的模型。加入物理先验特征后，各网络结构之间的差距在 0.4 pp 以内，相对 TCN、MLP、Transformer 并不显著；因此在算力受限的场景，可以用同一特征表示配合轻量的 TCN（9.6 万参数）部署。

<p align="center"><img src="docs/figures/confusion_matrices.png" width="760"></p>

### 2. 物理先验特征的作用

<p align="center"><img src="docs/figures/feature_effect.png" width="820"></p>

| 模型 | Macro-F1 原始输入 | Macro-F1 + 特征 | Δ | 过渡区 原始输入 | 过渡区 + 特征 |
|---|---|---|---|---|---|
| MLP | 95.47 | 96.74 | +1.26 | 65.25 | 88.30 |
| TCN | 95.67 | 96.76 | +1.09 | 69.48 | 88.40 |
| LSTM | 94.53 | 96.43 | +1.89 | 62.65 | 84.33 |
| Bi-LSTM | 95.39 | 96.41 | +1.02 | 67.40 | 85.17 |
| Transformer | 95.00 | 96.72 | +1.72 | 68.93 | 89.33 |
| DualBranch-Fusion | 95.91 | 96.81 | +0.90 | 70.37 | 89.63 |

物理先验特征让每一种模型都获得提升，并把动作起止阶段（标签变化前后 50 帧）的准确率提高了 18–23 pp，使学习方法在这一指标上也超过规则法。只使用原始输入时，DualBranch-Fusion 在 8 种方法中 Macro-F1 最高（95.91%，见 [results/raw_input.csv](results/raw_input.csv)）。

### 3. 消融实验（原始输入，5 折中的前 3 折）

<p align="center"><img src="docs/figures/ablation.png" width="560"></p>

* 因果卷积 Stem（−1.12 pp）、Transformer（−0.77）、回归辅助任务（−0.75）、不确定性加权损失（与固定权重相比 −0.31）都有正贡献；门控融合的贡献很小（−0.08）。
* 窗口 8 → 32 → 64 依次变好；32 帧在精度和计算量之间取得平衡。3 帧窗口 + MinMax 归一化 + 固定损失权重的普通双分支网络低 1.24 pp。
* 幅值/噪声增强在合并两个会话训练时没有帮助（−0.76），因此最终配置不使用增强。

### 4. 提前意图预测（5 折中的前 3 折）

<p align="center"><img src="docs/figures/early_prediction.png" width="560"></p>

| Macro-F1 (%) | h = 0 | h = 50 | h = 100 | h = 200 |
|---|---|---|---|---|
| 规则法 | 87.22 | 86.05 | 85.28 | 83.71 |
| TCN | 95.40 | 94.46 | 93.62 | 92.10 |
| LSTM | 93.92 | 93.30 | 92.65 | 91.27 |
| Transformer | 94.19 | **94.58** | **93.78** | **92.29** |
| DualBranch-Fusion（原始输入） | 95.46 | 94.53 | 93.68 | 91.20 |
| DualBranch-Fusion | **96.14** | – | – | 91.95 |

提前 200 ms 预测时，深度模型仍有 91–92% 的 Macro-F1，比规则法高约 8 pp。在提前预测设定下，回归分支对未来力的预测优于朴素的"保持上一帧"预测（h = 200 时技能分数为正），可作为控制前馈。

### 5. 部署指标

| 指标 | 数值 |
|---|---|
| 单帧 CPU 推理（TorchScript，1 线程，p50 / p99） | DualBranch-Fusion 2.59 / 3.77 ms；TCN 1.11 / 2.04 ms；LSTM 0.62 / 1.24 ms；MLP 0.03 / 0.04 ms |
| 推理频率 | 每个 1 kHz 数据包都进入窗口，主模型 DualBranch-Fusion 每 5 包推理一次（200 Hz 决策）；需要 1 kHz 决策时，可用同一特征表示配合 TCN 或 MLP 的轻量方案 |
| 后处理（概率平均 10 帧 + 防抖 5 帧） | 准确率基本不变，**决策切换次数减少 32%**（40.7 → 27.6 次/分钟），起始延迟增加约 9 ms |
| 力驱动轨迹跟随（回放 + 模拟机械臂） | 完成整条路径，偏离规划路径最大 0.09 mm；松手或 STOP 时冻结 |

### 6. 系统化调参、多种子复核与数据审计

在上述配置之外，又做了 7 轮共 **338 组**实验（[技术报告 §4.8](docs/TECHNICAL_REPORT.md)）。所有选择都只看 5 折的验证录制，选定后才在测试集上评估一次。

**① 单种子调参不可靠。** 固定验证划分、只换训练种子，同一配置的验证 Macro-F1 波动约 0.9 pp。单种子时看起来最好的配置（如权重衰减 1e-3），多种子平均后反而更差。因此最终对比统一采用 **5 折 × 3 个种子**。

**② 公平对比：给最强基线同等的调参预算。** 两个新方法（多步长辅助任务、规则特征遮蔽）、知识蒸馏以及 13 项常规超参数在验证集上都没有稳定收益，DualBranch-Fusion 的原配置已接近最优。为避免"只调自己的模型"带来的偏差，也给最强基线 TCN 做了同等调参（最佳为学习率 3e-3）。最终测试结果：

<p align="center"><img src="docs/figures/final_multiseed.png" width="840"></p>

| 模型（5 折 × 3 种子） | 参数量 | Acc (%) | Macro-F1 (%) | 过渡区 (%) | DualBranch-Fusion 更好的折数、差值、p 值 |
|---|---|---|---|---|---|
| 规则法 | 0 | 92.13 ± 1.67 | 88.38 ± 1.85 | 88.03 | 5/5，+8.34 pp，p = 0.001 |
| MLP + 特征 | 274 k | 97.15 ± 1.61 | 96.75 ± 1.75 | 88.36 | 3/5，−0.04，p = 0.60 |
| TCN + 特征（默认） | 96 k | 97.16 ± 1.61 | 96.73 ± 1.79 | 89.06 | 2/5，−0.02，p = 0.75 |
| TCN + 特征（调参） | 96 k | 97.27 ± 1.48 | 96.84 ± 1.67 | 89.86 | 1/5，−0.13，p = 0.06 |
| **DualBranch-Fusion + 特征（本项目）** | 764 k | 97.18 ± 1.55 | 96.71 ± 1.77 | 88.38 | – |

在多种子、公平调参的条件下，DualBranch-Fusion 相对规则法的优势稳定显著，与各深度基线在统计上持平（差异均在 0.13 pp 以内，p ≥ 0.06）：网络结构已不是瓶颈，精度主要来自物理先验特征表示。DualBranch-Fusion 作为主模型，额外提供交互力预测输出和完整的模块消融；算力受限时，可以用同一特征表示配合调参后的 TCN（9.6 万参数，`checkpoints/tcn_tuned_fold0.pt`）作为轻量方案。种子集成（+0.03）与 HMM 解码都没有带来实质提升：HMM 只是另一个延迟与抖动之间的权衡点（切换次数 −16%，过渡区准确率 −2.5 pp）。

**③ 剩余错误来自数据，而不是模型。** 77% 的错误出现在稳态段，且 102 条录制中的 6 条集中了 84% 的错误。不依赖模型的标签审计（[scripts/audit_labels.py](scripts/audit_labels.py)）发现，其中 2 条录制沿标签方向的力在约 100% 的有效帧上都是反向的，疑似放错文件夹或传感器符号有误。排除这 2 条后，DualBranch-Fusion 的测试 Macro-F1 从 96.71% 变为 97.45%；而从训练集中去掉它们几乎没有影响（以 TCN 为例，+0.04），说明模型对少量标签噪声是鲁棒的。主结果始终以完整测试集为准。

### 7. 局限

只用一个会话的数据训练、在另一个会话上测试时，学习方法的泛化不如规则法稳定：两次采集的施力大小相差 2–6 倍，跨轴耦合的方式也不同（[results/cross_session.csv](results/cross_session.csv)）。
合并多会话数据训练可以解决这一问题；进一步提升需要更多操作者、更多会话的数据，详见[技术报告](docs/TECHNICAL_REPORT.md) §5。

## 系统架构

```
 KWR46A 六维力传感器 ──28B 帧──▶ hardware.parse_frames ──▶ ZeroOffsetCalibrator
     (串口/UDP/CSV 回放)                                         │ 1 kHz
                                                                ▼
                       inference.StreamingIntentPredictor  (因果中值滤波 → 归一化 → 滑窗 → TorchScript 模型)
                                 │ 7 类粗意图 + 下一时刻力预测
                                 ▼
                       postprocess.reclassify + AbnormalVoter  (12 状态：小/大力拖动、进/退钻、异常)
                                 │
              ┌──────────────────┴───────────────────┐
              ▼                                      ▼
  control.IntentController                control.ForceGuidedFollower
  （平移/旋转随动，防抖，故障安全）           （B 样条 + 切向投影力 + 指数平滑）
              └──────────────► control.DianaRobot / MockRobot ◄──┘
```

## 快速开始

> 原始录制数据暂不公开（见 [data/README.md](data/README.md)）。下面的流程可以用格式相同的**合成数据**完整跑通；文中的结果来自真实数据，已保存在 `results/`。

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu   # 或对应 CUDA 版本
pip install -r requirements.txt
python -m pytest                                                      # 48 项测试
```

```powershell
# 1) 生成合成数据，并在其上训练 DualBranch-Fusion（冒烟测试，几分钟）
python scripts/make_synthetic_data.py
python scripts/train.py --config configs/synthetic.yaml --set data.fold=0
# 2) 离线闭环演示（无需硬件；没有真实数据时自动回放合成录制）
python scripts/run_realtime.py --ckpt checkpoints/dualbranch_fusion_fold0.pt --decision-every 5
python scripts/demo_trajectory.py --ckpt checkpoints/dualbranch_fusion_fold0.pt
# 3) 真机
python scripts/run_realtime.py --ckpt <model.pt> --sensor serial --port COM4 --robot diana --diana-api <DianaApi/bin> --calib 1000
```

有真实数据（放在 `data/raw/session1|2/`）时，可以复现全部实验：

```powershell
python scripts/train.py --config configs/dualbranch_fusion.yaml --set data.fold=0   # 单个模型
python scripts/benchmark.py --suite benchmark benchmark_extra raw_input ablation horizon cross_session --workers 2
python scripts/reevaluate.py; python scripts/aggregate.py; python scripts/make_figures.py
```

## 目录结构

```
configs/            YAML 配置（default / dualbranch_fusion / synthetic；_base_ 继承 + 命令行 --set 覆盖）
data/               数据说明；data/raw/（不公开）、data/synthetic/（脚本生成）
checkpoints/        DualBranch-Fusion 主模型与 TCN 轻量方案的示例权重（第 1 折训练所得）
src/surgintent/
  data/             读取、录制级划分、预处理（随 checkpoint 序列化）、GPU 滑窗数据集与增强
  models/           DualBranch-Fusion、物理先验特征、DualBranch 与 5 个深度基线 + 规则法
  engine/           训练器（AMP/余弦/早停/EMA）、多任务损失、指标（过渡区准确率/起始延迟/技能分数）
  postprocess/      物理引导再分类、异常投票、时序平滑、防抖
  inference/        流式预测器、零偏校准
  hardware/         六维力传感器协议（串口/UDP/回放）
  control/          机械臂抽象（Diana/Mock）、意图控制器、力驱动轨迹跟随
scripts/            训练、实验调度、重评估、汇总、作图、延迟、演示
tests/              48 项单元测试（协议、因果性、划分、特征、辅助任务、HMM、训练/部署一致性、控制）
results/            汇总表（tables.md、*.csv）
docs/               技术报告、图表
```

## 文档

* [技术报告](docs/TECHNICAL_REPORT.md)：问题定义、数据、方法、全部实验与讨论
* [全部结果表](results/tables.md)

## License

MIT，见 [LICENSE](LICENSE)。实验平台为思灵 Diana 7 Med 七自由度协作机械臂与坤维 KWR46A / KWR75B 六维力传感器；厂商 SDK（DianaApi）不随本仓库分发。
