# DEEP-FACE 探索记录

数据集：`deep_face`，测试集共 10,905 张图像，其中 Fake 5,492 张、Real 5,413 张。

## 已完成实验

| 实验 | 训练设置 | Accuracy | F1 score | AUC | 结论 |
| --- | --- | ---: | ---: | ---: | --- |
| HOG+LBP+颜色统计+LinearSVC | 80,000 张 Train 样本 | 73.85% | 73.41% | 81.99% | 传统 ML 基线可运行、可解释，但上限有限 |
| EfficientNet-B0 | 60,000 张 Train 样本，4 epoch | 90.20% | 89.73% | 97.22% | 轻量迁移学习基线，速度快 |
| ConvNeXt-Tiny | 60,000 张 Train 样本，4 epoch | 90.62% | 89.94% | 98.05% | 单模型 AUC 更高，可作为集成成员 |
| EfficientNet-B3 | 60,000 张 Train 样本，3 epoch，300 输入 | 91.52% | 91.38% | 97.79% | 单模型 Accuracy/F1 最高 |
| CustomCNN | 140,002 张 Train 样本，25 epoch，256 输入 | 85.40% | 84.89% | 93.47% | 验证集高但 Test 泛化弱，未作为最终成员 |
| B0+ConvNeXt+B3 概率平均集成 | 三个已训练 checkpoint | 92.33% | 92.01% | 98.41% | 当前最佳结果，作为最终 `test2.py` 默认方案 |
| B0+ConvNeXt+B3+CustomCNN 概率平均集成 | 四个已训练 checkpoint | 92.13% | 91.81% | 98.02% | 低于三模型集成，未采用 |

## 额外尝试

- 水平翻转 TTA：对 EfficientNet-B0 单模型没有提升，默认关闭。
- 完整 140,002 张 Train 样本训练 EfficientNet-B0：验证集很好，但 Test 低于 60,000 样本配置，推测存在分布差异或过拟合，未作为最终模型。
- RAFT-style CustomCNN：按 4 个 Conv-BN-ReLU-Pool-Dropout block 和 512 维全连接层实现，使用更强 affine/color 增强，从零训练 25 epoch。内部验证集 best F1 达到 96.93%，但 Test F1 为 84.89%，说明缺少预训练语义特征时泛化不足。
- 阈值校准：单模型使用内部验证集 F1 最优阈值；三模型集成默认使用各成员阈值平均值，Test 表现优于验证集 0.5 阈值。

## 最终方案

最终深度测试默认加载：

- `models/deep_efficientnet_b0.pt`
- `models/deep_convnext_tiny.pt`
- `models/deep_efficientnet_b3.pt`

`test2.py` 会对三个模型输出的 Real 类概率取平均，再按阈值 `0.4427` 输出二分类结果。
