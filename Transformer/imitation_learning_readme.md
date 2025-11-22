# Imitation Learning Pipeline 使用指南

## 项目简介

本项目实现了一个模仿学习（Imitation Learning, IL）训练管线。原始版本支持多模态输入（图像 + 状态），用于预测机器人 TCP + gripper 的动作序列。但在你的使用场景中：

- **输入**：1D 时间序列（gripper 位置 + gripper 力）
- **输出**：1D 时间序列（未来的 gripper 位置）

因此，你需要在本项目的框架下：

1. **最小化模型** —— 删除图像和 TCP 模态，仅保留 gripper\_pos 与 gripper\_force 输入，并预测 gripper\_pos。
2. **重写 dataloader** —— 根据新的输入/输出维度定义 `.pt` 文件格式和加载逻辑。
3. **计算归一化统计** —— 在训练前生成 `norm_stats.pt` 并存放到数据目录中。

本 README 将逐步说明如何完成上述步骤。

---

## 目录结构

```
.
├── dataloader
│   ├── compute_normalization_from_pt_abs.py   # 归一化统计计算脚本
│   ├── __init__.py
│   └── minimal_gripper_loader_abs.py          # 数据加载器定义
├── models
│   ├── __init__.py
│   └── transformer_policy_decoder_vit.py      # Transformer 模型定义
└── train.py                                   # 主训练入口脚本
```

### 关键文件

- **dataloader/minimal\_gripper\_loader\_abs.py**：定义了 `PTAbsoluteEpisodeDataset`，说明了 `.pt` 文件的数据格式。你需要基于此文件编写一个简化版 dataloader，仅处理 `(gripper_pos, gripper_force)` → `gripper_pos`。
- **dataloader/compute\_normalization\_from\_pt\_abs.py**：用于计算数据的均值和标准差，生成 `norm_stats.pt`。
- **models/transformer\_policy\_decoder\_vit.py**：定义了 `TransformerPolicy` 模型。你需要在此基础上，写一个简化版模型，完全去掉视觉与 TCP 通道，仅基于状态序列预测。
- **train.py**：训练入口，包含训练循环、优化器、scheduler、日志与 checkpoint 保存逻辑。

---

## 数据准备

### 1. `.pt` 文件格式

每个 episode 对应一个 `.pt` 文件，需至少包含：

- `gripper_pos`: `[T]` （输入 + 预测目标）
- `gripper_force`: `[T]` （输入）

你需要 **删除其他 modality（images, tcp\_pose 等）**，保证 dataloader 和模型与简化后的输入/输出维度一致。

最终状态拼接结果：

```
[gripper_pos, gripper_force] -> [T, 2]
```

预测目标：

```
未来的 gripper_pos -> [H, 1]
```

### 2. 数据归一化

运行：

```bash
python dataloader/compute_normalization_from_pt_abs.py \
    --pt_dir your_data_dir/train \
    --save_path your_data_dir/norm_stats.pt
```

生成 `norm_stats.pt`，其中包含：

- `state_mean`, `state_std`
- `target_mean`, `target_std`

---

## 模型改造

原始模型 `TransformerPolicy` 包含：

- ViTBackboneFrozen (图像编码)
- 状态投影 (Linear)
- Transformer 编码器/解码器
- Action Query + Linear Head 输出 delta 动作

在你的任务中：

- **完全删除图像和 TCP 输入**。
- **输入维度**：2 (`gripper_pos`, `gripper_force`)
- **输出维度**：1 (`gripper_pos`)
- **模型主体**：保留 Transformer 或替换为更轻量的 LSTM/MLP。

---

## 训练运行

### 默认训练

```bash
python train.py
```

训练脚本会：

- 从 dataloader 加载数据
- 使用 `norm_stats.pt` 归一化
- 训练模型并保存 checkpoint 到：`logs/checkpoints_xxx/`
- 保存可视化结果到：`logs/plots_xxx/`
- 使用 **wandb** 记录日志（可选）

### 参数配置

在 `train.py` 内部定义：

- `NUM_EPOCHS = 50`
- `BATCH_SIZE = 24`
- `SEQ_LEN = 30`
- `HORIZON = 5`
- `LR = 5e-5`

根据你的数据规模，你可以调整这些超参数。

---

## 快速开始步骤（针对你的场景）

1. **最小化模型**：编写一个仅接受 `(gripper_pos, gripper_force)` 输入，输出未来 `gripper_pos` 的简化模型。
2. **重写 dataloader**：只处理 `[gripper_pos, gripper_force]` 作为状态，目标为未来的 `gripper_pos`。
3. **准备数据**：将你的序列保存为 `.pt` 文件，字段仅包含 `gripper_pos` 和 `gripper_force`。
4. **生成归一化参数**：
   ```bash
   python dataloader/compute_normalization_from_pt_abs.py --pt_dir your_data_dir/train --save_path your_data_dir/norm_stats.pt
   ```
5. **运行训练**：
   ```bash
   python train.py
   ```
6. **检查输出**：
   - checkpoint 会保存到 `logs/checkpoints_xxx/`
   - 预测结果和可视化会保存到 `logs/plots_xxx/`

---

## 总结

- **第一步**：改造模型，删去所有不需要的模态，仅保留 `(gripper_pos, gripper_force)`。
- **第二步**：重写 dataloader，与简化模型对齐。
- **第三步**：准备数据并计算归一化。
- **第四步**：运行训练并调试。

这样你就可以用本项目框架快速搭建起一个基于 gripper 序列的模仿学习训练流程。

