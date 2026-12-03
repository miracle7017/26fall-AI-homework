# 实验三 · CIFAR-10 图像分类

实验比较同一个三层 CNN 使用与不使用随机裁剪和水平翻转的结果。两组共用数据划分、初始化、批次顺序和训练设置。每组先在验证集选权重，再在固定测试集上各评估一次。补充消融沿用原划分和训练预算，增加仅裁剪、仅翻转两个配置，按验证准确率比较四种设置。

先用约 9 万参数的三层 CNN，是为了在 CPU 上完成同预算的多组对照。第一层步幅为 2，能减少后续卷积处理的空间位置，但细小边缘也可能因此较早丢失。此次没有测量不同步幅的耗时或准确率。

## 复现运行

本次在 Linux、Python 3.12、4 个 CPU 线程上运行。进入仓库的 `experiment3/`，建议在虚拟环境中安装依赖。CPU 复现可使用下列命令。Windows 也可使用，在 PowerShell 中用同样的命令逐行执行。

```powershell
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python train.py --device cpu --threads 4 --seed 42 --epochs 12 --batch-size 256 --output rerun
python train.py --device cpu --threads 4 --seed 42 --epochs 12 --batch-size 256 --output rerun --ablation-only
```

想用 GPU 时，请按 [PyTorch 安装页](https://pytorch.org/get-started/locally/) 选择与驱动匹配的 PyTorch 和 torchvision，然后运行时传入 `--device cuda`。直接运行脚本时，选择器会优先使用可用的 CUDA。运行时版本、设备和数值实现可能带来细微差异。

首次运行会下载约 163 MiB 的 CIFAR-10 Python 压缩包。若官方下载慢，可从[数据集官网](https://cave.cs.toronto.edu/kriz/cifar.html)手动下载，核验 MD5 为 `c58f30108f718f92721af3b95e74349a`，将 `cifar-10-batches-py/` 解压到 `data/` 下。代码使用 torchvision 核验文件。如果数据放在其他位置，传入 `--data <目录>`。本次运行使用与官网 MD5 一致的原始包。

第二条训练命令只拟合两个单增强配置；两组的最佳权重均由验证准确率决定，数值同分取较早轮次。四组的初始化和每轮样本排列相同；增强使用另一条随机数流，为每张图都抽取裁剪坐标和翻转标记，由配置决定是否应用。这使仅裁剪、仅翻转组也能与组合组匹配对应的随机变换。

实际运行时，多伦多大学下载较慢，最终使用下载后通过官网 MD5 校验的镜像原包。两组主实验先运行，单增强实验在修订时补跑，因此补充结果只做验证集比较。验证集同时用于选择最佳轮次，最高验证准确率应视为开发指标。

## 输出与报告

- `results/ablation.json` 记录两组单增强实验的设置、各轮指标与最佳轮次。
- `results/metrics.json` 记录运行设置、RGB 统计量、逐轮 loss/accuracy、两组最佳轮次及测试结果。
- `results/*_predictions.csv` 保存官方测试集的零起始索引、真实与预测类别编号、最大 softmax 分数。类别编号顺序见 JSON 的 `classes`。
- `results/curves.png` 同时画了两组的训练与验证曲线。`*_confusion.png` 的行是真实、列是预测，每行 1,000 张。`*_errors.png` 展示各模型的高频误分类样本。
- 每次运行会保存两份验证集最佳权重（`*.pt`）。验证集准确率相同时保留较早轮次，组间同分时选基线。仓库里的预测和图片可以直接用于核验报告。
- 用 `python build_report.py` 从归档结果和 `error_notes.txt` 重建 PDF。若用新种子，误分类图片和索引会变化，应先根据新一轮的图改写样本观察。

训练集每类 4,500 张，验证集每类 500 张。标准化只使用训练图像的通道均值与标准差。训练曲线反映当轮逐批累积的结果，增强组的训练输入是随机变换后的图像。验证和测试统一使用原图的标准化输入与评估模式。

## 从已归档的预测复算统计

```powershell
python analysis.py --results results
```

脚本不需要启动训练。它检查两份 CSV 的测试索引、标签和混淆矩阵，再复算双侧精确 McNemar 检验、按测试图配对的 20,000 次 bootstrap、各类由对变错与由错变对的计数，以及十个等宽区间的 ECE。完整结果见 `results/analysis.json`。报告生成脚本直接调用相同计算，因此 PDF 与终端采用同一口径。

提交时把包含本 README 的 `experiment3/` 目录放到课程作业仓库根目录。已有其他实验目录应保留。手动推送后，从报告首页打开 GitHub 链接，核对最新提交中能访问本目录和 README。
