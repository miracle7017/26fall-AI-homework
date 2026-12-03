"""Train two small CNNs on CIFAR-10 and export their evaluation."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import CIFAR10


class SmallCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(96 * 4 * 4, 10),
        )


def split_indices(labels, seed):
    generator = np.random.default_rng(seed)
    by_class = [generator.permutation(np.flatnonzero(labels == c)) for c in range(10)]
    train = np.concatenate([indices[500:] for indices in by_class])
    val = np.concatenate([indices[:500] for indices in by_class])
    return torch.from_numpy(train), torch.from_numpy(val)


def augment(images, rng, crop=True, flip=True):
    # Draw both variables to match the crop/flip streams across experimental groups.
    count = len(images)
    offsets = torch.randint(9, (2, count, 1, 1), generator=rng).to(images.device)
    reverse = torch.rand(count, 1, 1, generator=rng).to(images.device) < 0.5
    line = torch.arange(32, device=images.device)
    rows = line.view(1, 32, 1)
    cols = torch.where(reverse, 31 - line, line) if flip else line
    if crop:
        rows = rows + offsets[0]
        cols = cols + offsets[1]
        images = F.pad(images, (4, 4, 4, 4), mode="reflect")
    pixels = images.permute(0, 2, 3, 1)
    batch = torch.arange(count, device=images.device).view(-1, 1, 1)
    return pixels[batch, rows, cols].permute(0, 3, 1, 2).contiguous(memory_format=torch.channels_last)


def run_epoch(model, images, labels, indices, args, optimizer=None, rng=None, crop=False, flip=False):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct = 0.0, 0
    predictions, confidences = [], []
    with torch.set_grad_enabled(training):
        for batch in indices.split(args.batch_size):
            x, y = images[batch].to(args.device), labels[batch].to(args.device)
            x = x.contiguous(memory_format=torch.channels_last)
            if rng is not None:
                x = augment(x, rng, crop=crop, flip=flip)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            pred = logits.detach().argmax(dim=1)
            loss_sum += loss.item() * len(batch)
            correct += (pred == y).sum().item()
            if not training:
                predictions.append(pred.cpu())
                confidences.append(logits.softmax(dim=1).amax(dim=1).cpu())
    metrics = {"loss": loss_sum / len(indices), "accuracy": correct / len(indices)}
    if not training:
        return metrics, torch.cat(predictions), torch.cat(confidences)
    return metrics


def fit(name, images, labels, train, val, args):
    torch.manual_seed(args.seed)
    model = SmallCNN().to(device=args.device, memory_format=torch.channels_last)
    batches = torch.Generator().manual_seed(args.seed)
    crops = torch.Generator().manual_seed(args.seed + 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    crop = name in ("crop_only", "crop_flip")
    flip = name in ("flip_only", "crop_flip")
    history, best = [], None
    for epoch in range(1, args.epochs + 1):
        shuffled = train[torch.randperm(len(train), generator=batches)]
        tr = run_epoch(model, images, labels, shuffled, args, optimizer,
                       crops if crop or flip else None, crop, flip)
        va, _, _ = run_epoch(model, images, labels, val, args)
        history.append({"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                        "train": tr, "val": va})
        print(f"{name} {epoch:2d}/{args.epochs} train={tr['accuracy']:.4f} "
              f"val={va['accuracy']:.4f} val_loss={va['loss']:.4f}", flush=True)
        if best is None or va["accuracy"] > best["val"]["accuracy"]:
            best = history[-1]
            torch.save(model.state_dict(), args.output / f"{name}.pt")
        schedule.step()
    model.load_state_dict(torch.load(args.output / f"{name}.pt", map_location=args.device,
                                     weights_only=True))
    return model, {"best": best, "history": history}


def save_curves(results, output):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.05), layout="constrained")
    for axis, metric, title in zip(axes, ("loss", "accuracy"), ("Cross-entropy", "Accuracy (%)")):
        for (name, result), color in zip(results["runs"].items(), ("#3766a3", "#b4512b")):
            history = result["history"]
            for split, style in (("train", "--"), ("val", "-")):
                values = [row[split][metric] * (100 if metric == "accuracy" else 1) for row in history]
                axis.plot([row["epoch"] for row in history], values, style, color=color,
                          label=f"{name} / {split}")
        axis.set(xlabel="Epoch", ylabel=title)
        axis.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.savefig(output / "curves.png", dpi=180)
    plt.close(fig)


def save_test(name, result, pred, conf, dataset, labels, output):
    matrix = np.bincount((10 * labels + pred).numpy(), minlength=100).reshape(10, 10)
    counts = matrix.sum(axis=1)
    assert matrix.sum() == len(labels) and np.all(counts == 1000)
    result["confusion"] = matrix.tolist()
    result["class_accuracy"] = (matrix.diagonal() / counts).tolist()
    pairs = sorted(((int(matrix[i, j]), i, j) for i in range(10) for j in range(10) if i != j),
                   key=lambda pair: (-pair[0], pair[1], pair[2]))
    result["top_errors"] = pairs[:3]
    with (output / f"{name}_predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["test_index", "true", "predicted", "max_softmax"])
        writer.writerows(zip(range(len(labels)), labels.tolist(), pred.tolist(), conf.tolist()))

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1000)
    ax.set(xticks=range(10), yticks=range(10), xticklabels=dataset.classes,
           yticklabels=dataset.classes, xlabel="Predicted class", ylabel="True class")
    ax.tick_params(axis="x", labelrotation=45)
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=7,
                color="white" if value > 500 else "#11243b")
    fig.savefig(output / f"{name}_confusion.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(8.4, 4.3), layout="constrained")
    result["examples"] = []
    for col, (_, actual, guessed) in enumerate(pairs[:3]):
        candidates = torch.where((labels == actual) & (pred == guessed))[0]
        ordered = sorted(candidates.tolist(), key=lambda i: (-conf[i].item(), i))
        for row, index in enumerate(ordered[:2]):
            ax = axes[row, col]
            ax.imshow(dataset.data[index], interpolation="nearest")
            ax.set_title(f"#{index}  true: {dataset.classes[actual]}\n"
                         f"predicted: {dataset.classes[guessed]} | "
                         f"max softmax {conf[index]:.1%}", fontsize=8)
            ax.axis("off")
            result["examples"].append({"index": index, "true": actual, "predicted": guessed,
                                       "confidence": conf[index].item()})
    fig.savefig(output / f"{name}_errors.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ablation-only", action="store_true",
                        help="Train the single-augmentation groups and evaluate on validation only")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("epochs, batch size and threads must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    train_set = CIFAR10(args.data, train=True, download=True)
    train, val = split_indices(np.array(train_set.targets), args.seed)
    assert len(train) == 45000 and len(val) == 5000
    assert len(set(train.tolist()) | set(val.tolist())) == 50000
    labels = torch.tensor(train_set.targets)
    raw = train_set.data
    mean = raw[train.numpy()].mean(axis=(0, 1, 2)) / 255
    std = raw[train.numpy()].std(axis=(0, 1, 2)) / 255

    def normalize(data):
        pixels = torch.from_numpy(data).to(torch.float32).div_(255)
        return pixels.sub_(torch.tensor(mean, dtype=torch.float32)).div_(
            torch.tensor(std, dtype=torch.float32)).permute(0, 3, 1, 2)

    images = normalize(raw)
    results = {"seed": args.seed, "device": args.device, "epochs": args.epochs,
               "batch_size": args.batch_size, "threads": args.threads,
               "torch": torch.__version__, "numpy": np.__version__,
               "mean": mean.tolist(), "std": std.tolist(),
               "parameters": sum(p.numel() for p in SmallCNN().parameters()),
               "classes": train_set.classes, "runs": {}}
    if args.ablation_only:
        for name in ("crop_only", "flip_only"):
            _, results["runs"][name] = fit(name, images, labels, train, val, args)
        (args.output / "ablation.json").write_text(json.dumps(results, indent=2) + "\n",
                                                    encoding="utf-8")
        return

    models = {}
    for name in ("baseline", "crop_flip"):
        models[name], results["runs"][name] = fit(name, images, labels, train, val, args)
    results["selected"] = max(models, key=lambda name: results["runs"][name]["best"]["val"]["accuracy"])

    test_set = CIFAR10(args.data, train=False, download=False)
    test_images = normalize(test_set.data)
    test_labels = torch.tensor(test_set.targets)
    for name, model in models.items():
        metrics, pred, conf = run_epoch(model, test_images, test_labels,
                                       torch.arange(len(test_set)), args)
        result = results["runs"][name]
        result["test"] = metrics
        save_test(name, result, pred, conf, test_set, test_labels, args.output)
        print(f"{name}: official test accuracy = {metrics['accuracy']:.2%}", flush=True)
    save_curves(results, args.output)
    (args.output / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
