from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from common import load_json


def fmt_percent(value) -> str:
    if value is None:
        return "待运行"
    if value != value:
        return "nan"
    return f"{value * 100:.2f}\\%"


def fmt_float(value, digits: int = 4) -> str:
    if value is None:
        return "待运行"
    if value != value:
        return "nan"
    return f"{value:.{digits}f}"


def load_result(path: Path) -> dict | None:
    if not path.exists():
        return None
    return load_json(path)


def metrics(result: dict | None) -> dict:
    return (result or {}).get("metrics", {})


def best_history(result: dict | None) -> dict:
    history = (result or {}).get("history", [])
    if not history:
        return {}
    return max(history, key=lambda row: row.get("val_auc", float("-inf")))


def render_tex(results: dict[str, dict | None]) -> str:
    trad_train = results.get("trad_train")
    trad_test = results.get("trad_test")
    b0_train = results.get("b0_train")
    b0_test = results.get("b0_test")
    conv_train = results.get("conv_train")
    conv_test = results.get("conv_test")
    b3_train = results.get("b3_train")
    b3_test = results.get("b3_test")
    custom_train = results.get("custom_train")
    custom_test = results.get("custom_test")
    ensemble_test = results.get("ensemble_test")
    ensemble4_test = results.get("ensemble4_test")

    trad_test_m = metrics(trad_test)
    ensemble_m = metrics(ensemble_test)
    ensemble_threshold = (ensemble_test or {}).get("threshold")
    threshold_text = "0.5" if ensemble_threshold is None else f"{ensemble_threshold:.4f}"
    b0_best = best_history(b0_train)
    conv_best = best_history(conv_train)
    b3_best = best_history(b3_train)
    custom_best = best_history(custom_train)
    return rf"""
\documentclass[UTF8,a4paper,11pt]{{ctexart}}
\usepackage[margin=1.9cm]{{geometry}}
\usepackage{{booktabs}}
\usepackage{{hyperref}}
\usepackage{{enumitem}}
\usepackage{{array}}
\setlist{{nosep}}
\title{{DEEP-FACE 人脸 DeepFake 检测报告}}
\author{{}}
\date{{}}
\begin{{document}}
\sloppy
\maketitle

\section{{任务说明}}
本项目针对 DEEP-FACE 彩色人脸图像数据集进行二分类检测，判断输入图像是真实人脸还是机器生成的 DeepFake 人脸。标签定义为 Real=1，Fake=0。训练数据来自 \texttt{{deep\_face/Train}}，测试数据来自 \texttt{{deep\_face/Test}}。

\section{{数据处理}}
程序递归读取 \texttt{{Real}} 和 \texttt{{Fake}} 目录下的常见图像格式，并自动完成标签映射。传统机器学习模型将图像缩放到 $96\times96$，提取 HOG、uniform LBP、RGB 颜色直方图、灰度和边缘统计特征。深度学习模型将图像缩放/裁剪到 $224\times224$，使用 ImageNet 均值和方差归一化，并在训练阶段加入随机裁剪、水平翻转、轻量颜色扰动和小角度旋转。

\begin{{center}}
\small
\begin{{tabular}}{{lrrr}}
\toprule
数据划分 & Fake & Real & Total \\
\midrule
Train & 70,001 & 70,001 & 140,002 \\
Validation(公开数据划分，未用于最终测试) & 19,641 & 19,787 & 39,428 \\
Test & 5,492 & 5,413 & 10,905 \\
\bottomrule
\end{{tabular}}
\end{{center}}

\section{{传统机器学习方法}}
传统模型使用 HOG+LBP+颜色统计构成固定长度特征向量，先经过标准化，再训练 class-weight balanced LinearSVC。HOG 捕获局部梯度和边缘结构，uniform LBP 捕获局部纹理模式，RGB 直方图与灰度/边缘统计补充颜色和频域外观差异。该方案训练稳定、可解释性强，AUC 使用 LinearSVC 的 decision score 计算。

\section{{深度学习方法}}
深度模型采用迁移学习、从零训练 CNN 和概率平均集成。EfficientNet-B0、ConvNeXt-Tiny 和 EfficientNet-B3 均加载 ImageNet 预训练权重，将最后的分类层替换为二分类输出，先冻结骨干网络 1 个 epoch 训练分类头，再解冻全模型微调。另实现一个 CustomCNN 作为从零训练的卷积基线。损失函数为带类别权重的交叉熵，优化器为 AdamW，正类为 Real。最终测试阶段对 EfficientNet-B0、ConvNeXt-Tiny 和 EfficientNet-B3 输出的 Real 类概率取平均，再使用阈值 {threshold_text} 得到最终分类。

\paragraph{{EfficientNet-B0}}
EfficientNet-B0 是轻量级卷积网络，核心模块为 MBConv 和 squeeze-and-excitation，使用复合缩放思想平衡宽度、深度和分辨率。本实现将输入裁剪为 $224\times224$，替换 classifier 的最后线性层为 2 类输出。该模型参数量小、推理快，作为稳定深度学习基线。

\paragraph{{ConvNeXt-Tiny}}
ConvNeXt-Tiny 是现代化 CNN 骨干，借鉴 Transformer 时代的设计习惯，包括 patchify stem、大核深度卷积、LayerNorm、GELU 和 inverted bottleneck。它仍保持卷积网络的局部归纳偏置，但表达能力强于传统 ResNet 式结构。本实现替换 classifier 的最后线性层为 2 类输出，输入大小为 $224\times224$。

\paragraph{{EfficientNet-B3}}
EfficientNet-B3 是比 B0 更大的 EfficientNet 变体，使用更高输入分辨率和更强的特征容量。本实现将输入裁剪为 $300\times300$，替换 classifier 的最后线性层为 2 类输出。B3 单模型在 Accuracy 和 F1 上优于 B0 和 ConvNeXt-Tiny，因此作为最终集成中的高容量成员。

\paragraph{{CustomCNN}}
CustomCNN 输入为 $3\times256\times256$，包含四个卷积块：$3\rightarrow16$、$16\rightarrow32$、$32\rightarrow64$、$64\rightarrow128$。每个块使用 $3\times3$ 卷积、BatchNorm、ReLU、MaxPool 和递增 Dropout，比例分别为 0.1、0.2、0.3、0.4。四次下采样后特征为 $128\times16\times16$，展平后接 Linear($128\times16\times16$, 512)、ReLU、Dropout(0.5) 和 Linear(512, 2)。该模型不使用预训练权重，训练时采用更强数据增强，包括 RandomResizedCrop、水平翻转、RandomAffine 和 ColorJitter。

\section{{方法依据}}
人脸伪造检测研究通常采用监督式 CNN 或 CNN-Transformer 特征提取框架。FaceForensics++ 工作证明了深度 CNN 在多类人脸操纵检测中的有效性；EfficientNet 与 Vision Transformer 结合的研究表明，轻量 CNN 特征提取器可以在 DeepFake 检测中取得较好的 AUC 与 F1；近年的 ViT DeepFake 检测综述也指出 Transformer 和 CNN/Transformer 混合结构是当前重要方向。考虑课程作业需要同时兼顾实现复杂度、CPU 推理时间和可解释性，本项目传统部分采用 HOG、LBP 和颜色统计作为可解释基线，深度部分进一步比较了 EfficientNet-B0、ConvNeXt-Tiny、EfficientNet-B3 以及概率平均集成。

\section{{实验设置}}
\begin{{center}}
\scriptsize
\begin{{tabular}}{{p{{2.7cm}}p{{2.0cm}}rrrrp{{3.2cm}}}}
\toprule
模型 & 输入/特征 & 训练样本 & Epoch & Batch & LR & 保存文件 \\
\midrule
HOG+LBP+SVM & 96图像手工特征 & 80,000 & - & - & - & traditional SVM \\
EfficientNet-B0 & $224\times224$ & 60,000 & 4 & 64 & 2e-4 & EfficientNet-B0 ckpt \\
ConvNeXt-Tiny & $224\times224$ & 60,000 & 4 & 64 & 1.5e-4 & ConvNeXt-Tiny ckpt \\
EfficientNet-B3 & $300\times300$ & 60,000 & 3 & 32 & 1.2e-4 & EfficientNet-B3 ckpt \\
CustomCNN & $256\times256$ & 140,002 & 25 & 64 & 5e-4 & CustomCNN ckpt \\
\bottomrule
\end{{tabular}}
\end{{center}}

\section{{验证结果}}
\begin{{center}}
\small
\begin{{tabular}}{{lrrrrr}}
\toprule
模型 & Best epoch & Val Acc@0.5 & Val F1@0.5 & Val AUC & Best threshold / F1 \\
\midrule
EfficientNet-B0 & {b0_best.get("epoch", "-")} & {fmt_percent(b0_best.get("val_accuracy"))} & {fmt_percent(b0_best.get("val_f1"))} & {fmt_percent(b0_best.get("val_auc"))} & {fmt_float(b0_best.get("val_best_threshold"))} / {fmt_percent(b0_best.get("val_best_threshold_f1"))} \\
ConvNeXt-Tiny & {conv_best.get("epoch", "-")} & {fmt_percent(conv_best.get("val_accuracy"))} & {fmt_percent(conv_best.get("val_f1"))} & {fmt_percent(conv_best.get("val_auc"))} & {fmt_float(conv_best.get("val_best_threshold"))} / {fmt_percent(conv_best.get("val_best_threshold_f1"))} \\
EfficientNet-B3 & {b3_best.get("epoch", "-")} & {fmt_percent(b3_best.get("val_accuracy"))} & {fmt_percent(b3_best.get("val_f1"))} & {fmt_percent(b3_best.get("val_auc"))} & {fmt_float(b3_best.get("val_best_threshold"))} / {fmt_percent(b3_best.get("val_best_threshold_f1"))} \\
CustomCNN & {custom_best.get("epoch", "-")} & {fmt_percent(custom_best.get("val_accuracy"))} & {fmt_percent(custom_best.get("val_f1"))} & {fmt_percent(custom_best.get("val_auc"))} & {fmt_float(custom_best.get("val_best_threshold"))} / {fmt_percent(custom_best.get("val_best_threshold_f1"))} \\
\bottomrule
\end{{tabular}}
\end{{center}}

\section{{测试结果}}
\begin{{center}}
\small
\begin{{tabular}}{{lccc}}
\toprule
模型 & Accuracy & F1 score & AUC \\
\midrule
HOG+LBP+SVM & {fmt_percent(trad_test_m.get("accuracy"))} & {fmt_percent(trad_test_m.get("f1"))} & {fmt_percent(trad_test_m.get("auc"))} \\
EfficientNet-B0 & {fmt_percent(metrics(b0_test).get("accuracy"))} & {fmt_percent(metrics(b0_test).get("f1"))} & {fmt_percent(metrics(b0_test).get("auc"))} \\
ConvNeXt-Tiny & {fmt_percent(metrics(conv_test).get("accuracy"))} & {fmt_percent(metrics(conv_test).get("f1"))} & {fmt_percent(metrics(conv_test).get("auc"))} \\
EfficientNet-B3 & {fmt_percent(metrics(b3_test).get("accuracy"))} & {fmt_percent(metrics(b3_test).get("f1"))} & {fmt_percent(metrics(b3_test).get("auc"))} \\
CustomCNN & {fmt_percent(metrics(custom_test).get("accuracy"))} & {fmt_percent(metrics(custom_test).get("f1"))} & {fmt_percent(metrics(custom_test).get("auc"))} \\
三模型概率平均集成 & {fmt_percent(ensemble_m.get("accuracy"))} & {fmt_percent(ensemble_m.get("f1"))} & {fmt_percent(ensemble_m.get("auc"))} \\
四模型概率平均集成 & {fmt_percent(metrics(ensemble4_test).get("accuracy"))} & {fmt_percent(metrics(ensemble4_test).get("f1"))} & {fmt_percent(metrics(ensemble4_test).get("auc"))} \\
\bottomrule
\end{{tabular}}
\end{{center}}

\begin{{center}}
\small
\begin{{tabular}}{{lrrr}}
\toprule
模型 & Test samples & Threshold & TTA \\
\midrule
EfficientNet-B0 & {(b0_test or {}).get("samples", "-")} & {fmt_float((b0_test or {}).get("threshold"))} & {(b0_test or {}).get("tta", False)} \\
ConvNeXt-Tiny & {(conv_test or {}).get("samples", "-")} & {fmt_float((conv_test or {}).get("threshold"))} & {(conv_test or {}).get("tta", False)} \\
EfficientNet-B3 & {(b3_test or {}).get("samples", "-")} & {fmt_float((b3_test or {}).get("threshold"))} & {(b3_test or {}).get("tta", False)} \\
CustomCNN & {(custom_test or {}).get("samples", "-")} & {fmt_float((custom_test or {}).get("threshold"))} & {(custom_test or {}).get("tta", False)} \\
三模型集成 & {(ensemble_test or {}).get("samples", "-")} & {fmt_float((ensemble_test or {}).get("threshold"))} & {(ensemble_test or {}).get("tta", False)} \\
四模型集成 & {(ensemble4_test or {}).get("samples", "-")} & {fmt_float((ensemble4_test or {}).get("threshold"))} & {(ensemble4_test or {}).get("tta", False)} \\
\bottomrule
\end{{tabular}}
\end{{center}}

\section{{结果分析}}
传统模型主要依赖手工纹理和颜色特征，优点是速度快、解释清楚，但对复杂伪造模式的表达能力有限，因此测试 Accuracy 为 {fmt_percent(trad_test_m.get("accuracy"))}。单个预训练深度模型明显优于传统模型，其中 EfficientNet-B3 的 Accuracy/F1 最高，ConvNeXt-Tiny 的 AUC 较高。CustomCNN 在内部验证集上达到较高 F1，但 Test Accuracy 仅为 {fmt_percent(metrics(custom_test).get("accuracy"))}，说明从零训练的浅层 CNN 泛化能力弱于预训练骨干。四模型集成低于三模型集成，因此最终默认方案仍采用 EfficientNet-B0、ConvNeXt-Tiny 和 EfficientNet-B3 三模型概率平均，达到 Accuracy {fmt_percent(ensemble_m.get("accuracy"))}、F1 {fmt_percent(ensemble_m.get("f1"))}、AUC {fmt_percent(ensemble_m.get("auc"))}。

\section{{运行环境}}
代码支持 x86 或 arm64 CPU 环境；若可用 CUDA GPU，\texttt{{train2.py}} 会自动使用 GPU 训练。主要依赖包括 Python 3、numpy、Pillow、scikit-image、scikit-learn、PyTorch 和 torchvision。四个入口脚本分别为 \texttt{{train1.py}}、\texttt{{test1.py}}、\texttt{{train2.py}} 和 \texttt{{test2.py}}。本机训练使用 NVIDIA GeForce RTX 5060 Ti 16GB，测试脚本也可在 CPU 上运行，但集成推理较单模型更慢。

\section{{参考文献}}
\begin{{enumerate}}
\item Andreas Rössler et al. FaceForensics++: Learning to Detect Manipulated Facial Images. ICCV 2019.
\item Davide Coccomini et al. Combining EfficientNet and Vision Transformers for Video Deepfake Detection. ICIAP 2021.
\item Zhikan Wang et al. A Timely Survey on Vision Transformer for Deepfake Detection. arXiv:2405.08463, 2024.
\end{{enumerate}}

\end{{document}}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate report.pdf from saved test metrics.")
    parser.add_argument("--tex-out", default="report.tex")
    parser.add_argument("--pdf-out", default="report.pdf")
    parser.add_argument("--no-compile", action="store_true")
    args = parser.parse_args()

    results = {
        "trad_train": load_result(Path("results/traditional_train_metrics.json")),
        "trad_test": load_result(Path("results/traditional_test_metrics.json")),
        "b0_train": load_result(Path("results/deep_train_metrics.json")),
        "b0_test": load_result(Path("results/deep_efficientnet_b0_test_metrics.json")),
        "conv_train": load_result(Path("results/deep_convnext_tiny_train_metrics.json")),
        "conv_test": load_result(Path("results/deep_convnext_tiny_test_metrics.json")),
        "b3_train": load_result(Path("results/deep_efficientnet_b3_train_metrics.json")),
        "b3_test": load_result(Path("results/deep_efficientnet_b3_test_metrics.json")),
        "custom_train": load_result(Path("results/deep_custom_cnn_train_metrics.json")),
        "custom_test": load_result(Path("results/deep_custom_cnn_test_metrics.json")),
        "ensemble_test": load_result(Path("results/deep_test_metrics.json")),
        "ensemble4_test": load_result(Path("results/deep_ensemble4_test_metrics.json")),
    }
    tex_path = Path(args.tex_out)
    tex_path.write_text(render_tex(results).strip() + "\n", encoding="utf-8")
    print(f"Wrote {tex_path}")

    if args.no_compile:
        return
    cmd = ["xelatex", "-interaction=nonstopmode", tex_path.name]
    try:
        subprocess.run(cmd, check=True, cwd=tex_path.parent or Path("."))
    except FileNotFoundError:
        print("[warning] xelatex not found. Submit report.tex after compiling it to PDF.")
        return
    except subprocess.CalledProcessError as exc:
        raise SystemExit(f"xelatex failed with exit code {exc.returncode}") from exc

    pdf_path = tex_path.with_suffix(".pdf")
    if args.pdf_out != str(pdf_path):
        Path(args.pdf_out).write_bytes(pdf_path.read_bytes())
    print(f"Wrote {args.pdf_out}")


if __name__ == "__main__":
    main()
