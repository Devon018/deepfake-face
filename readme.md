# DEEP-FACE 人脸 DeepFake 检测

本目录实现《机器学习 NIS3363》大作业中的 DEEP-FACE 部分，包含传统机器学习模型和深度学习模型两套流程。

## 目录要求

代码目录需要和数据集目录保持如下相对关系：

```text
--deep_face/
  --Train/
    --Real/
    --Fake/
  --Test/
    --Real/
    --Fake/
--your_code_dir/
  --train1.py
  --test1.py
  --train2.py
  --test2.py
```

默认数据路径为 `../deep_face`。如果数据在其他位置，可以设置环境变量：

```bash
export DEEP_FACE_DIR=/path/to/deep_face
```

或运行脚本时传入 `--data-dir /path/to/deep_face`。

## 运行环境

推荐环境：

- Python 3.10 或更新版本
- x86/arm64 CPU 均可运行
- 深度学习训练建议使用 CUDA GPU；没有 GPU 时也可在 CPU 上运行，但训练会较慢

安装依赖：

```bash
pip install -r requirements.txt
```

主要依赖包括 `numpy`、`pillow`、`scikit-image`、`scikit-learn`、`torch` 和 `torchvision`。

## 传统机器学习模型

训练：

```bash
python train1.py
```

测试：

```bash
python test1.py
```

默认模型保存到：

```text
models/traditional_hog_lbp_svm.joblib
```

传统模型使用 HOG、uniform LBP、RGB 颜色直方图、灰度和边缘统计特征，并训练 class-weight balanced LinearSVC。

## 深度学习模型

训练：

```bash
python train2.py
```

测试：

```bash
python test2.py
```

默认模型保存到：

```text
models/deep_efficientnet_b0.pt
```

`train2.py` 默认训练 EfficientNet-B0。训练时优先加载 ImageNet 预训练权重；如果当前环境无法联网下载权重，程序会退回随机初始化。

本提交包额外训练了 ConvNeXt-Tiny 和 EfficientNet-B3。无参数运行 `python test2.py` 时，会自动使用 `models/` 中存在的以下 checkpoint 做概率平均集成：

```text
models/deep_efficientnet_b0.pt
models/deep_convnext_tiny.pt
models/deep_efficientnet_b3.pt
```

如果只想测试单个模型，可以显式传入：

```bash
python test2.py --model-in models/deep_efficientnet_b3.pt
```

本提交也实现了从零训练的 `custom_cnn`。它不会使用预训练权重，默认输出到 `models/deep_custom_cnn.pt`：

```bash
python train2.py --model custom_cnn --image-size 256 --epochs 25 --batch-size 64 --lr 0.0005
python test2.py --model-in models/deep_custom_cnn.pt
```

更完整的复现实验命令为：

```bash
PYTHONUNBUFFERED=1 python train2.py --model custom_cnn --image-size 256 --epochs 25 --batch-size 64 --lr 0.0005 --weight-decay 0.0001 --freeze-backbone-epochs 0 --max-train-samples 0
python test2.py --model-in models/deep_custom_cnn.pt --metrics-out results/deep_custom_cnn_test_metrics.json
python test2.py --model-in models/deep_efficientnet_b0.pt models/deep_convnext_tiny.pt models/deep_efficientnet_b3.pt models/deep_custom_cnn.pt --metrics-out results/deep_ensemble4_test_metrics.json
```

常用调参命令示例：

```bash
python train2.py --epochs 12 --batch-size 32 --lr 0.0002
```

如果显存较小：

```bash
python train2.py --batch-size 16
```

复现本提交包中三个深度模型的命令：

```bash
python train2.py --model efficientnet_b0 --model-out models/deep_efficientnet_b0.pt --max-train-samples 60000 --epochs 4 --batch-size 64 --num-workers 4 --lr 0.0002 --freeze-backbone-epochs 1 --seed 42
python train2.py --model convnext_tiny --model-out models/deep_convnext_tiny.pt --metrics-out results/deep_convnext_tiny_train_metrics.json --max-train-samples 60000 --epochs 4 --batch-size 64 --num-workers 4 --lr 0.00015 --freeze-backbone-epochs 1 --seed 7
python train2.py --model efficientnet_b3 --model-out models/deep_efficientnet_b3.pt --metrics-out results/deep_efficientnet_b3_train_metrics.json --max-train-samples 60000 --epochs 3 --batch-size 32 --image-size 300 --num-workers 4 --lr 0.00012 --freeze-backbone-epochs 1 --seed 13
```

## 输出指标

`test2.py` 会使用训练时在验证集上选择的 F1 最优阈值；如果模型文件中没有阈值，则默认使用 0.5。也可以通过 `--threshold 0.5` 手动覆盖阈值。
`test2.py` 还支持 `--tta` 打开水平翻转测试时增强；当前正式结果未启用 TTA，因为实测略低。

`test1.py` 和 `test2.py` 都会输出：

- Accuracy
- F1 score
- AUC

最后一行格式为：

```text
Accuracy **%. F1 **%.
```

测试结果还会保存到：

```text
results/traditional_test_metrics.json
results/deep_test_metrics.json
```

如果只想做临时验证，可以用 `--metrics-out tmp/results/xxx.json` 将指标写到临时目录，避免覆盖正式测试结果。

当前完整 `Test` 集结果：

| 模型 | Accuracy | F1 score | AUC |
| --- | ---: | ---: | ---: |
| 传统机器学习 HOG+LBP+SVM | 73.85% | 73.41% | 81.99% |
| EfficientNet-B0 深度模型 | 90.20% | 89.73% | 97.22% |
| ConvNeXt-Tiny 深度模型 | 90.62% | 89.94% | 98.05% |
| EfficientNet-B3 深度模型 | 91.52% | 91.38% | 97.79% |
| CustomCNN 深度模型 | 85.40% | 84.89% | 93.47% |
| B0+ConvNeXt+B3 集成 | 92.33% | 92.01% | 98.41% |
| B0+ConvNeXt+B3+CustomCNN 集成 | 92.13% | 91.81% | 98.02% |

## 生成报告

完成测试后运行：

```bash
python make_report.py
```

该命令会根据 `results/` 中的指标生成：

```text
report.tex
report.pdf
```

如果系统没有 `xelatex`，可以先运行：

```bash
python make_report.py --no-compile
```

然后手动将 `report.tex` 编译为 `report.pdf`。

## 打包提交

确认 `report.pdf` 已生成，且模型文件已经保存在 `models/` 后，运行：

```bash
python package_submission.py 你的学号
```

生成的 `你的学号.zip` 不会包含 `deep_face` 数据集。

## 提交前检查

- `python train1.py` 可以完成训练并保存传统模型
- `python test1.py` 可以输出 Accuracy、F1、AUC
- `python train2.py` 可以完成训练并保存深度模型
- `python test2.py` 可以加载默认三模型集成并输出 Accuracy、F1、AUC
- `python make_report.py` 可以生成 `report.pdf`
- `python package_submission.py 你的学号` 可以生成最终 zip
- zip 中不包含 `deep_face` 数据集
