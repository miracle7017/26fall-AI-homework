"""Rebuild the five-page PDF from the archived experiment results."""
import argparse
import json
from html import escape
from pathlib import Path

import fitz

from analysis import analyze


REPOSITORY = "https://github.com/miracle7017/26fall-AI-homework"
STYLE = """
body {font-family: sans-serif; color:#172534; font-size:11pt; line-height:1.63}
h1 {font-size:23pt; line-height:1.25; margin:0 0 12pt; color:#153451}
h2 {font-size:15pt; margin:11pt 0 5pt; color:#153451}
p {margin:0 0 8pt}
a {color:#23568e;}
table {border-collapse:collapse; width:100%; margin:5pt 0 9pt}
th,td {border:1px solid #c5d1dd; padding:4pt 6pt; text-align:left; line-height:1.3}
th {background:#eaf0f5;}
.figure {text-align:center; margin:4pt 0}
.caption {font-size:9.5pt; line-height:1.42; color:#37485a; margin:3pt 0 8pt}
.note {font-size:10pt; color:#37485a;}
"""


def table(head, rows):
    header = "".join(f"<th>{escape(str(cell))}</th>" for cell in head)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in row) + "</tr>"
                   for row in rows)
    return f"<table><tr>{header}</tr>{body}</table>"


def figure(name, width, caption):
    return (f'<p class="figure"><img src="{name}" width="{width}"/></p>'
            f'<p class="caption">{caption}</p>')


def build(results, output, observations):
    data = json.loads((results / "metrics.json").read_text(encoding="utf-8"))
    runs = data["runs"]
    ablation = json.loads((results / "ablation.json").read_text(encoding="utf-8"))
    for key in ("seed", "device", "threads", "epochs", "batch_size", "torch", "numpy",
                "mean", "std", "classes", "parameters"):
        if ablation[key] != data[key]:
            raise ValueError(f"Ablation setting does not match original run: {key}")
    comparisons = runs | ablation["runs"]
    validation = {name: run["best"]["val"]["accuracy"] for name, run in comparisons.items()}
    crop_effect = 100 * (validation["crop_only"] - validation["baseline"])
    flip_effect = 100 * (validation["flip_only"] - validation["baseline"])
    add_flip = 100 * (validation["crop_flip"] - validation["crop_only"])
    interaction = 100 * (validation["crop_flip"] - validation["crop_only"]
                         - validation["flip_only"] + validation["baseline"])
    ablation_table = table(
        ["裁剪", "不翻转", "水平翻转"],
        [("无", f"{validation['baseline']:.2%}", f"{validation['flip_only']:.2%}"),
         ("有", f"{validation['crop_only']:.2%}", f"{validation['crop_flip']:.2%}")],
    )
    selected = data["selected"]
    best = runs[selected]
    names = {"baseline": "基线", "crop_flip": "裁剪＋翻转"}
    class_names = data["classes"]
    val_delta = (runs["crop_flip"]["best"]["val"]["accuracy"]
                 - runs["baseline"]["best"]["val"]["accuracy"]) * 100
    test_delta = (runs["crop_flip"]["test"]["accuracy"]
                  - runs["baseline"]["test"]["accuracy"]) * 100
    stats = analyze(results)
    only_baseline, only_aug = stats["lost"], stats["gained"]
    last = {name: run["history"][-1] for name, run in runs.items()}
    gaps = {name: 100 * (row["train"]["accuracy"] - row["val"]["accuracy"])
            for name, row in last.items()}
    pages = []

    architecture = table(
        ["阶段", "运算", "输出尺寸（通道×高×宽）"],
        [("输入", "RGB 图像", "3×32×32"),
         ("卷积块 1", "3×3 卷积，步幅 2，BN，ReLU", "32×16×16"),
         ("卷积块 2", "3×3 卷积，BN，ReLU，2×2 最大池化", "64×8×8"),
         ("卷积块 3", "3×3 卷积，BN，ReLU，2×2 最大池化", "96×4×4"),
         ("分类头", "展平后接全连接层", "10 个 logits")],
    )
    pages.append(f"""
<h1>用轻量 CNN 分类 CIFAR-10 图像</h1>
<p>GitHub 仓库：<a href="{REPOSITORY}">{REPOSITORY}</a><br/>
当代人工智能实验三 · 图像分类</p>
<p>在同一网络和训练预算下，基线与「随机裁剪＋水平翻转」的官方测试准确率分别为
{runs['baseline']['test']['accuracy']:.2%} 和 {runs['crop_flip']['test']['accuracy']:.2%}，
相差 {test_delta:.2f} 个百分点。另补跑仅裁剪、仅翻转两组，在验证集拆解两种增强的作用。</p>
<h2>1　数据与划分</h2>
<p>CIFAR-10 包含 60,000 张 32×32 彩色图片、10 类 [1]。从官方的 50,000 张
训练图像中按类别独立打乱，每类抽 500 张做验证、其余 4,500 张做训练。固定种子
{data['seed']}，训练／验证／测试分别为 45,000／5,000／10,000 张。保留官方测试集，
在原两组训练和权重选择结束后统一评估。补充消融只在验证集评估。</p>
<p>像素除以 255 后，对每个 RGB 通道做 (x−均值)/标准差。统计量只从 45,000 张训练图计算，
再用于验证和测试。训练增强也只作用于训练图。</p>
<h2>2　模型结构</h2>
{architecture}
<p>每个卷积核在同一层的各空间位置共享权重，各层独立学习各自的卷积核。BatchNorm（BN）在训练时使用小批量统计量，
在评估时使用训练积累的运行统计量 [2]。最大池化压缩空间尺寸。分类头输出原始 logits，
直接交给交叉熵计算损失，预测取分数最高的类别。模型共有 {data['parameters']:,} 个可训练参数，
从随机初始化开始训练。三层结构便于逐层检查特征图大小，首层步幅 2 减少后续卷积的
空间计算量，适合用 CPU 完成同预算对照。</p>
""")

    summary = table(
        ["组别", "最佳轮次", "验证准确率", "测试准确率", "测试损失"],
        [(names[name], run["best"]["epoch"], f"{run['best']['val']['accuracy']:.2%}",
          f"{run['test']['accuracy']:.2%}", f"{run['test']['loss']:.4f}")
         for name, run in runs.items()],
    )
    pages.append(f"""
<h1>训练设置与对照结果</h1>
<h2>3　控制变量</h2>
<p>四组使用相同划分、模型初始化、每轮样本顺序和超参数。批大小 {data['batch_size']}，
共 {data['epochs']} 轮，AdamW [3] 的初始学习率 0.002、权重衰减 0.001，
每轮后调用 CosineAnnealingLR（无重启）[4]。每组独立保存验证准确率最高的权重，
同分取较早轮次。使用 {data['device'].upper()}（{data['threads']} 线程）和
PyTorch {data['torch']}。</p>
<p>基线组仅标准化。增强组额外将每张图反射填充 4 像素，均匀随机裁回 32×32，再以
50% 概率水平翻转。裁剪模拟轻微位置偏移，水平翻转改变图像左右方向。这两项在补充实验中分别开关。</p>
<h2>4　主实验与补充消融</h2>
{figure("curves.png", 460, "图 1　两组每轮的交叉熵和准确率。训练值来自当轮小批量累计，"
        "增强组训练值含变换，验证值来自原图和当轮结束时的权重。")}
{summary}
<p>从基线切换到组合增强后，最佳验证准确率变化 {val_delta:+.2f} 个百分点，测试准确率变化
{test_delta:+.2f} 个百分点。在同一批测试图中，仅基线判对的有 {only_baseline:,} 张，
仅增强组判对的有 {only_aug:,} 张。</p>
<p>最后一轮的训练与验证准确率之差在基线组为 {gaps['baseline']:.2f} 个百分点，在增强组为
{gaps['crop_flip']:.2f} 个百分点。基线训练准确率较高，仍需看原图验证集判断泛化。
训练输入不同，且训练指标在一轮中边更新边累计，两个差值无法作为同口径的泛化差距。</p>
<p><b>2×2 补充消融</b>　表中为各组选中权重的验证准确率。仅裁剪与仅翻转分别较基线变化
{crop_effect:+.2f}、{flip_effect:+.2f} 个百分点。在已有裁剪时加入翻转，验证准确率变化
{add_flip:+.2f} 个百分点。组合增益减去两项单独增益为 {interaction:+.2f} 个百分点，
该差值只描述本次运行。</p>
{ablation_table}
""")

    class_table = table(
        ["类别", "基线", "裁剪＋翻转", "类别", "基线", "裁剪＋翻转"],
        [tuple(cell for i in (left, left + 5)
               for cell in (class_names[i], f"{runs['baseline']['class_accuracy'][i]:.1%}",
                            f"{runs['crop_flip']['class_accuracy'][i]:.1%}"))
         for left in range(5)],
    )
    highest = max(range(10), key=best["class_accuracy"].__getitem__)
    lowest = min(range(10), key=best["class_accuracy"].__getitem__)
    pairs = "、".join(f"{class_names[i]} 被判为 {class_names[j]}（{count} 张）"
                     for count, i, j in best["top_errors"])
    improved = sum(a > b for a, b in zip(runs["crop_flip"]["class_accuracy"],
                                         runs["baseline"]["class_accuracy"], strict=True))
    pages.append(f"""
<h1>测试集混淆矩阵与分类表现</h1>
{figure(f"{selected}_confusion.png", 414, f"图 2　{names[selected]}组的测试集混淆矩阵。"
        "行是真实类别，列是预测类别。单元格为样本数，对角线为正确分类数，每行共 1,000 张。")}
{class_table}
<p>每类准确率为该类判对张数除以 1,000。整体准确率为对角线总和除以 10,000。
组合增强在 {improved} 个类别上优于基线。所选模型中，{class_names[highest]} 类准确率最高（{best['class_accuracy'][highest]:.1%}），
{class_names[lowest]} 类最低（{best['class_accuracy'][lowest]:.1%}）。最常见的三个错误方向为
{pairs}。错误方向按单元格计数排序，同分按类别索引。</p>
""")

    pairs_table = table(
        ["类别", "仅基线判对", "仅增强判对", "对错状态改变", "净增益（百分点）"],
        [(name, row["lost"], row["gained"], row["lost"] + row["gained"],
          f"{100 * (row['gained'] - row['lost']) / row['n']:+.1f}")
         for name, row in stats["by_class"].items()],
    )
    lo, hi = [100 * value for value in stats["bootstrap_ci"]]
    ece_base = stats["calibration"]["baseline"]["ece"]
    ece_aug = stats["calibration"]["crop_flip"]["ece"]
    p_value = f"{stats['mcnemar_p']:.2e}".split("e")
    pages.append(f"""
<h1>配对差异与预测置信度</h1>
<h2>5　同一批图像上的配对比较</h2>
<p>官方测试集上，两组均判对 {stats['both_correct']:,} 张，均判错 {stats['both_wrong']:,} 张。
其余 {only_baseline + only_aug:,} 张的对错状态发生改变。净增加 {only_aug - only_baseline} 张判对图像。
在两模型胜负对称的零假设下，双侧精确 McNemar 检验 [5] 的 p 值为
{p_value[0]} × 10<sup>{int(p_value[1])}</sup>。按图像整对有放回重采样
{stats['bootstrap_repeats']:,} 次，准确率差的 95% 自助法区间为 [{lo:+.2f}, {hi:+.2f}] 个百分点。
检验和区间比较的是这两份固定权重的测试预测，训练随机性仍需多种子重复估计。</p>
{pairs_table}
<p>以猫类为例，113 张从错变对，101 张从对变错，所以 214 张改变了对错状态，净增却只有 12 张。
只看逐类准确率容易漏掉这些样本层面的变化。</p>
<h2>6　置信度与正确率</h2>
<p>将每张图的最大 softmax 分数按 [0,1] 等宽分为 10 桶，在每个非空桶计算平均分数与实际正确率的
绝对差，再按桶样本数加权平均 [6]。基线组 ECE 为 {ece_base:.2%}，组合增强组为 {ece_aug:.2%}。
这是固定分箱下的描述性结果，数值会受分箱影响，也不能替代逐类校准检查。</p>
<p class="note">[5] McNemar, Q. (1947). <a href="https://doi.org/10.1007/BF02295996">Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages</a>. Psychometrika 12, 153–157.<br/>
[6] Guo, C., Pleiss, G., Sun, Y. &amp; Weinberger, K. Q. (2017). <a href="https://proceedings.mlr.press/v70/guo17a.html">On Calibration of Modern Neural Networks</a>. ICML, PMLR 70, 1321–1330.</p>
""")

    pages.append(f"""
<h1>误分类分析与实验局限</h1>
{figure(f"{selected}_errors.png", 417, "图 3　三个最高频错误方向各放两张图，"
        "每列按最高 softmax 分数从高到低排列，# 为官方测试集零起始索引。"
        "这些样本用于观察高分误判，softmax 分数未经概率校准。")}
{"".join(f"<p>{escape(note)}</p>" for note in observations)}
<h2>7　还能怎样验证</h2>
<p>本次只跑了一个随机种子，同步控制初始化和样本顺序可以减少组间干扰，
但无法估计不同初始化、划分和增强抽样带来的波动。后续可以固定数据划分，用至少
3 个种子重复训练，报告每个种子上的配对差值，检验各组排序是否稳定。最佳权重落在末轮，提示可以对比更长训练预算。</p>
<p>样本外观只能提示可能的误判原因。若要检验背景是否起作用，可在验证集中预先确定样本，
分别遮挡主体和背景，再比较预测分数变化。首层步幅 2 可能过早丢失细节，
可以在验证集比较步幅 1 的方案，同时记录计算量，最终再按预定方案评估。</p>
<h2>模型与数据参考文献</h2>
<p class="note">[1] Krizhevsky, A. (2009). <a href="https://cave.cs.toronto.edu/kriz/cifar.html">Learning Multiple Layers of Features from Tiny Images</a>. Technical report, University of Toronto.<br/>
[2] <span style="font-family:monospace">Ioffe</span>, S. &amp; Szegedy, C. (2015). <a href="https://proceedings.mlr.press/v37/ioffe15.html">Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift</a>. ICML, PMLR 37, 448–456.<br/>
[3] Loshchilov, I. &amp; Hutter, F. (2019). <a href="https://arxiv.org/abs/1711.05101">Decoupled Weight Decay Regularization</a>. ICLR.<br/>
[4] Loshchilov, I. &amp; Hutter, F. (2017). <a href="https://arxiv.org/abs/1608.03983">SGDR: Stochastic Gradient Descent with Warm Restarts</a>. ICLR. 本实验借用余弦衰减形式，<a href="https://docs.pytorch.org/docs/2.15/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html">实现未启用重启</a>。
</p>
""")

    doc = fitz.open()
    archive = fitz.Archive(str(results))
    for number, body in enumerate(pages, 1):
        page = doc.new_page(width=595.28, height=841.89)
        spare, scale = page.insert_htmlbox(fitz.Rect(47, 43, 548, 798), body, css=STYLE,
                                          archive=archive, scale_low=1)
        if spare < 0 or scale != 1:
            raise ValueError(f"Page {number} exceeds its layout area")
        page.draw_line((47, 811), (548, 811), color=(0.77, 0.82, 0.86), width=0.5)
        page.insert_text((47, 826), "CIFAR-10  /  EXPERIMENT 3", fontsize=8,
                         color=(0.29, 0.37, 0.44))
        page.insert_text((520, 826), f"{number} / {len(pages)}", fontsize=8,
                         color=(0.29, 0.37, 0.44))
    doc.subset_fonts()
    doc.save(str(output), garbage=4, deflate=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("experiment3_report.pdf"))
    parser.add_argument("--notes", type=Path, default=Path("error_notes.txt"))
    args = parser.parse_args()
    notes = [line.strip() for line in args.notes.read_text(encoding="utf-8").splitlines() if line.strip()]
    build(args.results, args.output, notes)
