from dataclasses import dataclass
from pathlib import Path
import csv

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, models, transforms


@dataclass(frozen=True)
class Run:
    name: str
    pretrained: bool
    lr: float
    size: int = 224
    batch: int = 16


PLANS = {
    "reference": (
        Run("baseline", True, 1e-5),
        Run("random", False, 1e-3),
        Run("pretrained", True, 1e-4),
    ),
    "controlled": (
        Run("pretrained", True, 1e-4, 32, 128),
        Run("random", False, 1e-4, 32, 128),
    ),
}
EPOCHS = 10
SEED = 42


def samples(root, size, download=True):
    rng = np.random.default_rng(SEED)
    resize = transforms.Compose([
        transforms.Resize(size), transforms.Grayscale(3), transforms.ToTensor()
    ])
    splits = []
    for train in (True, False):
        source = datasets.FashionMNIST(root, train=train, transform=resize, download=download)
        ids = rng.choice(len(source), len(source) // 5, replace=False)
        if size == 32:
            x = source.data[ids].float().unsqueeze(1) / 255
            x = F.interpolate(x, size=32, mode="bilinear", align_corners=False)
            subset = TensorDataset(x, source.targets[ids])
        else:
            subset = Subset(source, ids.tolist())
        splits.append((subset, ids))
    return splits


def classifier(pretrained, device):
    torch.manual_seed(SEED)
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model.to(device, memory_format=torch.channels_last)


def inputs(x, device):
    return x.to(device).expand(-1, 3, -1, -1).contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def summary(model, size):
    lines = [f"{'Stage':16} {'Output (C,H,W)':18} Parameters"]
    mode = model.training
    model.eval()
    x = torch.zeros(1, 3, size, size, device=next(model.parameters()).device)
    try:
        for name, layer in model.named_children():
            if name == "fc":
                x = x.flatten(1)
            x = layer(x)
            shape = " x ".join(map(str, x.shape[1:]))
            count = sum(p.numel() for p in layer.parameters())
            lines.append(f"{name:16} {shape:18} {count:>10,}")
        lines.append(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        return "\n".join(lines)
    finally:
        model.train(mode)


def batches(dataset, spec, shuffle):
    if spec.size == 32:
        indices = torch.randperm(len(dataset)) if shuffle else torch.arange(len(dataset))
        return (dataset[ids] for ids in indices.split(spec.batch))
    return DataLoader(dataset, batch_size=spec.batch, shuffle=shuffle)


def train_epoch(model, dataset, spec, optimizer, device):
    model.train()
    for x, y in batches(dataset, spec, True):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs(x, device)), y.to(device))
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def predict(model, dataset, spec, device):
    model.eval()
    logits, targets = [], []
    for x, y in batches(dataset, spec, False):
        logits.append(model(inputs(x, device)).cpu())
        targets.append(y)
    return torch.cat(logits), torch.cat(targets)


def write_results(folder, name, history, matrix, ids, y, pred):
    with (folder / f"{name}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("epoch", "loss", "accuracy"))
        writer.writerows(history)
    np.savetxt(folder / f"{name}_matrix.csv", matrix.numpy(), fmt="%d", delimiter=",")
    np.savetxt(folder / f"{name}_predictions.csv", np.column_stack((ids, y, pred)),
               fmt="%d", delimiter=",", header="index,true,predicted", comments="")


def fit(spec, splits, device, folder: Path):
    (train, _), (test, ids) = splits
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{spec.name}.pt"
    model = classifier(spec.pretrained and not path.exists(), device)
    optimizer = torch.optim.Adam(model.parameters(), lr=spec.lr)
    history = []
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != vars(spec):
            raise ValueError(f"Configuration differs from {path}")
        model.load_state_dict(state["net"])
        optimizer.load_state_dict(state["opt"])
        torch.set_rng_state(state["rng"])
        history = state["history"]
        del state
    structure = summary(model, spec.size)
    print(spec, structure, sep="\n")
    (folder / "summary.txt").write_text(structure + "\n", encoding="utf-8")
    for epoch in range(len(history) + 1, EPOCHS + 1):
        train_epoch(model, train, spec, optimizer, device)
        logits, y = predict(model, test, spec, device)
        pred = logits.argmax(1)
        loss = F.cross_entropy(logits, y).item()
        accuracy = (pred == y).sum().item() / len(y)
        matrix = torch.bincount(y * 10 + pred, minlength=100).reshape(10, 10)
        history.append((epoch, loss, accuracy))
        write_results(folder, spec.name, history, matrix, ids, y, pred)
        tmp = path.with_suffix(".tmp")
        torch.save(dict(net=model.state_dict(), opt=optimizer.state_dict(),
                        rng=torch.get_rng_state(), history=history, config=vars(spec)), tmp)
        tmp.replace(path)
        print(f"{spec.name} {epoch:02}/{EPOCHS}  loss={loss:.4f}  acc={accuracy:.2%}", flush=True)
