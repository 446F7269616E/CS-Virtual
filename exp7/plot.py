from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = "T-shirt Trouser Pullover Dress Coat Sandal Shirt Sneaker Bag Boot".split()


def matrix_plot(folder, name, epoch):
    matrix = np.loadtxt(folder / f"{name}_matrix.csv", delimiter=",", dtype=int)
    chart, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(10), LABELS, rotation=40, ha="right")
    ax.set_yticks(range(10), LABELS)
    ax.set(xlabel="Predicted", ylabel="True", title=f"{name.capitalize()} / Epoch {epoch}")
    for (i, j), n in np.ndenumerate(matrix):
        ax.text(j, i, str(n), ha="center", va="center",
                color="white" if n > matrix.max() / 2 else "#123650")
    chart.savefig(folder / f"{name}.png", dpi=160)
    plt.close(chart)


def curves(folder, names, filename):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for name, color in zip(names, ("#086986", "#bc5432")):
        epoch, loss, acc = np.loadtxt(folder / f"{name}.csv", skiprows=1, delimiter=",", ndmin=2).T
        for ax, y, title in zip(axes, (loss, acc * 100), ("Test cross-entropy", "Test accuracy (%)")):
            ax.plot(epoch, y, "o-", label=name.capitalize(), color=color)
            ax.set(title=title, xlabel="Epoch", xticks=epoch)
            ax.legend()
            ax.grid(alpha=.2)
        matrix_plot(folder, name, int(epoch[-1]))
    fig.savefig(folder / filename, dpi=160)
    plt.close(fig)


def render(folder):
    if (folder / "baseline.csv").exists():
        curves(folder, ["baseline"], "baseline_curves.png")
    curves(folder, ["pretrained", "random"], "curves.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?", default=Path("results_32"))
    render(parser.parse_args().folder)
