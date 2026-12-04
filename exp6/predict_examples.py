"""用正式训练保存的权重复核测试集，并显示部分实际预测。"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import FashionMNIST

from inception import CLASSES, ROOT, build_model, get_data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "fashion_mnist")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    result = args.results
    config = json.loads((result / "config.json").read_text(encoding="utf-8"))
    if config["mode"] != "fashion_mnist_transfer_learning":
        parser.error("该脚本仅处理 Fashion-MNIST 正式实验结果")
    _, subset = get_data(SimpleNamespace(
        data_dir=args.data_dir,
        seed=config["seed"],
        divisor=config["divisor"],
        smoke=False,
        reference_preprocessing=not config["imagenet_normalization"],
    ))
    # transform_input 是模型属性，加载 state_dict 不会恢复它。
    model = build_model(smoke=True, transform_input=config["pretrained"])
    checkpoint = args.model or result / "model.pth"
    model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    model.eval()

    actual, predicted = [], []
    with torch.inference_mode():
        for images, labels in DataLoader(subset, batch_size=config["batch_size"]):
            actual.extend(labels.tolist())
            predicted.extend(model(images).argmax(dim=1).tolist())

    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    original_matrix = np.loadtxt(result / "confusion_matrix.csv", dtype=int, delimiter=",")
    if not np.array_equal(matrix, original_matrix):
        raise RuntimeError("重新预测的混淆矩阵与正式训练的最终结果不一致")
    with (result / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("fashion_mnist_test_index", "actual", "predicted", "correct"))
        writer.writerows((i, CLASSES[a], CLASSES[p], int(a == p))
                         for i, a, p in zip(subset.indices, actual, predicted))

    raw = FashionMNIST(args.data_dir, train=False, download=False)
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.8), layout="constrained")
    for order, ax in enumerate(axes.flat):
        ax.set_axis_off()
        if order >= len(subset):
            continue
        idx = subset.indices[order]
        a, p = actual[order], predicted[order]
        ax.imshow(raw.data[idx], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"#{idx}  True: {CLASSES[a]}\nPred: {CLASSES[p]}",
                     fontsize=9, color="#236146" if a == p else "#a0352b")
    fig.suptitle("Fashion-MNIST / First 12 sampled test images")
    fig.savefig(result / "sample_predictions.png", dpi=160)
    plt.close(fig)
    print(f"Reproduced original confusion matrix: {np.trace(matrix)}/{matrix.sum()} correct.")


if __name__ == "__main__":
    main()
