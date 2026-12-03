"""Recompute paired test statistics from the original prediction CSVs."""
import argparse
import csv
import json
from math import comb
from pathlib import Path

import numpy as np


def analyze(results):
    metrics = json.loads((results / "metrics.json").read_text())
    runs = []
    for name in ("baseline", "crop_flip"):
        with (results / f"{name}_predictions.csv").open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        ids = np.array([int(r["test_index"]) for r in rows])
        labels = np.array([int(r["true"]) for r in rows])
        pred = np.array([int(r["predicted"]) for r in rows])
        confidence = np.array([float(r["max_softmax"]) for r in rows])
        if (not np.array_equal(ids, np.arange(10000)) or
                np.any((labels < 0) | (labels > 9) | (pred < 0) | (pred > 9)) or
                not np.all((0 <= confidence) & (confidence <= 1))):
            raise ValueError(f"Invalid test predictions for {name}")
        cm = np.bincount(10 * labels + pred, minlength=100).reshape(10, 10)
        if not np.array_equal(cm, metrics["runs"][name]["confusion"]):
            raise ValueError(f"Confusion matrix does not match archive for {name}")
        runs.append((labels, pred == labels, confidence))
    labels, base, base_score = runs[0]
    other_labels, augmented, augmented_score = runs[1]
    if not np.array_equal(labels, other_labels):
        raise ValueError("Prediction files must refer to the same images and labels")
    change = augmented.astype(int) - base.astype(int)
    lost, gained = int((change == -1).sum()), int((change == 1).sum())
    discordant = lost + gained
    p = min(1.0, 2 * sum(comb(discordant, i) for i in range(min(lost, gained) + 1))
            / (2 ** discordant))
    rng = np.random.default_rng(0)
    counts = np.bincount(change + 1, minlength=3)
    samples = rng.multinomial(len(change), counts / len(change), size=20000)
    ci = np.quantile((samples[:, 2] - samples[:, 0]) / len(change), [.025, .975])

    by_class = {}
    for i, name in enumerate(metrics["classes"]):
        subset = change[labels == i]
        by_class[name] = {"lost": int((subset == -1).sum()),
                          "gained": int((subset == 1).sum()),
                          "n": len(subset)}
    calibration = {}
    for name, correct, score in (("baseline", base, base_score),
                                 ("crop_flip", augmented, augmented_score)):
        bins = np.minimum((10 * score).astype(int), 9)
        records = []
        for i in range(10):
            mask = bins == i
            if mask.any():
                records.append({"lower": i / 10, "n": int(mask.sum()),
                                "confidence": float(score[mask].mean()),
                                "accuracy": float(correct[mask].mean())})
        ece = sum(row["n"] * abs(row["confidence"] - row["accuracy"]) for row in records) / len(score)
        calibration[name] = {"ece": ece, "bins": records}
    return {"lost": lost, "gained": gained, "both_correct": int((base & augmented).sum()),
            "both_wrong": int((~base & ~augmented).sum()), "mcnemar_p": p,
            "bootstrap_repeats": 20000, "bootstrap_seed": 0, "bootstrap_ci": ci.tolist(),
            "by_class": by_class, "calibration": calibration}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    print(json.dumps(analyze(args.results), indent=2))
