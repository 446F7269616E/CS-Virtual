import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from training import PLANS, classifier, samples, predict, summary
from plot import LABELS


def compare(root, checkpoints, folder):
    torch.set_num_threads(4)
    folder.mkdir(parents=True, exist_ok=True)
    _, (test, ids) = samples(root, 32, download=False)
    model = classifier(False, "cpu")
    for size in (32, 224):
        (folder / f"summary_{size}.txt").write_text(summary(model, size) + "\n", encoding="utf-8")
    results = {}
    for spec in PLANS["controlled"]:
        model.load_state_dict(torch.load(checkpoints / f"{spec.name}.pt",
                                         map_location="cpu", weights_only=True)["net"])
        logits, y = predict(model, test, spec, "cpu")
        results[spec.name] = logits.argmax(1).numpy()
    y = y.numpy()
    p, r = results["pretrained"], results["random"]
    with (folder / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "true", "pretrained", "random"])
        writer.writerows(zip(ids, y, p, r))
    groups = [
        ("Both correct", (p == y) & (r == y)),
        ("Only pretrained correct", (p == y) & (r != y)),
        ("Only random correct", (p != y) & (r == y)),
        ("Both incorrect", (p != y) & (r != y)),
    ]
    fig, axes = plt.subplots(4, 4, figsize=(11, 10), layout="constrained")
    for row, (title, mask) in zip(axes, groups):
        print(title, int(mask.sum()), flush=True)
        for ax in row:
            ax.set_axis_off()
        for ax, i in zip(row, np.flatnonzero(mask)[:4]):
            print(ids[i], LABELS[y[i]], LABELS[p[i]], LABELS[r[i]])
            ax.imshow(test[int(i)][0][0], cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"#{ids[i]}   {LABELS[y[i]]}", fontsize=11, weight="bold")
            for level, name, pred in [(1, "Pretrained", p[i]), (2, "Random", r[i])]:
                ax.text(.5, -.14 * level, f"{name}: {LABELS[pred]}", transform=ax.transAxes,
                        ha="center", fontsize=10, color="#096451" if pred == y[i] else "#ae3e1d")
    fig.savefig(folder / "examples.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--folder", type=Path, default=Path("runs/controlled"))
    args = parser.parse_args()
    compare(args.data, args.folder, args.folder)
