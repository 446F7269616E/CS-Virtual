"""实验6：Inception v3 迁移学习，Fashion-MNIST 十分类。"""
import argparse
import csv
import json
import platform
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision
from torchvision import datasets, transforms, models

ROOT = Path(__file__).resolve().parent
CLASSES = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

class SyntheticImages(Dataset):
    """独立生成灰度噪声图，仅用于验证程序流程。"""
    def __init__(self, seed, transform):
        self.images = np.random.default_rng(seed).integers(0, 256, (4, 28, 28), dtype=np.uint8)
        self.transform = transform
    def __len__(self):
        return len(self.images)
    def __getitem__(self, index):
        return self.transform(Image.fromarray(self.images[index])), index % 10


def get_data(args):
    ops = [transforms.Resize((299, 299)), transforms.Grayscale(num_output_channels=3), transforms.ToTensor()]
    if not args.reference_preprocessing:
        preset = models.Inception_V3_Weights.DEFAULT.transforms()
        ops.append(transforms.Normalize(preset.mean, preset.std))
    transform = transforms.Compose(ops)
    if args.smoke:
        return SyntheticImages(args.seed, transform), SyntheticImages(args.seed + 1, transform)
    datasets.FashionMNIST.mirrors = list(dict.fromkeys(datasets.FashionMNIST.mirrors + [
        'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/']))
    train = datasets.FashionMNIST(args.data_dir, train=True, download=True, transform=transform)
    test = datasets.FashionMNIST(args.data_dir, train=False, download=True, transform=transform)
    rng = np.random.default_rng(args.seed)
    def subset(data):
        count = len(data) // args.divisor
        if not count:
            raise ValueError('抽样比例过小')
        return Subset(data, rng.choice(len(data), count, replace=False).tolist())
    return subset(train), subset(test)


def build_model(smoke, *, transform_input=None):
    weights = None if smoke else models.Inception_V3_Weights.DEFAULT
    if transform_input is None:
        transform_input = weights is not None
    model = models.inception_v3(weights=weights, init_weights=False, transform_input=transform_input)
    # 参考代码只使用主分类器损失，加载权重后移除未使用的辅助分支。
    model.aux_logits = False
    model.AuxLogits = None
    model.fc = nn.Linear(model.fc.in_features, 10)
    return model


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, count = 0., 0, 0
    matrix = np.zeros((10, 10), dtype=int)
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            pred = logits.argmax(dim=1)
            loss_sum += loss.item() * len(y)
            correct += (pred == y).sum().item()
            count += len(y)
            if not training:
                np.add.at(matrix, (y.cpu().numpy(), pred.cpu().numpy()), 1)
    return loss_sum / count, correct / count, matrix


def save_results(output, history, matrix, smoke):
    with (output / 'metrics.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    title = 'Synthetic smoke test - NOT Fashion-MNIST' if smoke else 'Fashion-MNIST / Inception v3'
    epochs = [r['epoch'] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, key, ylabel in [(axes[0], 'loss', 'Cross-entropy loss'), (axes[1], 'accuracy', 'Accuracy')]:
        for split in ['train', 'test']:
            ax.plot(epochs, [r[f'{split}_{key}'] for r in history], 'o-', label=split)
        ax.set(xlabel='Epoch', ylabel=ylabel, xticks=epochs)
        ax.grid(alpha=.25)
        ax.legend()
    axes[1].set_ylim(0, 1.02)
    fig.suptitle(title)
    fig.savefig(output / 'training_curves.png', dpi=150)
    plt.close(fig)
    np.savetxt(output / 'confusion_matrix.csv', matrix, fmt='%d', delimiter=',')
    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    im = ax.imshow(matrix, cmap='Blues')
    labels = list(map(str, range(10))) if smoke else CLASSES
    ax.set(xticks=range(10), yticks=range(10), xticklabels=labels, yticklabels=labels,
           xlabel='Predicted label', ylabel='True label', title=title)
    ax.tick_params(axis='x', rotation=45)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, matrix[i, j], ha='center', va='center', color='white' if matrix[i,j]>matrix.max()/2 else 'black', fontsize=9)
    fig.colorbar(im, ax=ax, shrink=.8)
    fig.savefig(output / 'confusion_matrix.png', dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--epochs', type=int)
    p.add_argument('--batch-size', type=int)
    p.add_argument('--divisor', type=int, default=100)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', choices=['auto', 'cpu', 'mps', 'cuda'], default='auto')
    p.add_argument('--reference-preprocessing', action='store_true')
    p.add_argument('--smoke', action='store_true', help='随机权重、合成图像，不是迁移学习实验')
    p.add_argument('--save-model', action='store_true')
    p.add_argument('--checkpoint', type=Path, help='逐轮保存状态，有同一配置的存档时从下一轮继续')
    args = p.parse_args()
    args.epochs = args.epochs if args.epochs is not None else (1 if args.smoke else 10)
    args.batch_size = args.batch_size if args.batch_size is not None else (2 if args.smoke else 16)
    if min(args.epochs, args.batch_size, args.divisor, args.threads) < 1 or args.lr <= 0:
        p.error('数值参数必须为正')
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    name = args.device
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    if (name == 'cuda' and not torch.cuda.is_available()) or (name == 'mps' and not torch.backends.mps.is_available()):
        p.error(f'{name} 不可用，请选择 cpu 或 auto')
    device = torch.device(name)
    mode = 'synthetic_smoke_only' if args.smoke else 'fashion_mnist_transfer_learning'
    output = args.output_dir or ROOT / 'results' / ('smoke' if args.smoke else 'fashion_mnist')
    output.mkdir(parents=True, exist_ok=True)
    print(f'Mode: {mode}', flush=True)
    print(f'Python {platform.python_version()} | torch {torch.__version__} | torchvision {torchvision.__version__} | {device}', flush=True)
    train, test = get_data(args)
    model = build_model(args.smoke).to(device)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator)
    test_loader = DataLoader(test, batch_size=args.batch_size, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    config = dict(mode=mode, device=str(device), python=platform.python_version(), torch=str(torch.__version__), torchvision=torchvision.__version__, seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, divisor=None if args.smoke else args.divisor, lr=args.lr, train_size=len(train), test_size=len(test), input_shape=list(train[0][0].shape), pretrained=not args.smoke, imagenet_normalization=not args.reference_preprocessing, trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    config["threads"] = args.threads
    print(json.dumps(config, indent=2), flush=True)
    history = []
    device_rng = torch.cuda if name == 'cuda' else torch.mps if name == 'mps' else None
    if args.checkpoint and args.checkpoint.is_file():
        state = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if state['config'] != config:
            p.error('当前配置与训练存档不符')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        generator.set_state(state['loader_rng'])
        torch.set_rng_state(state['torch_rng'])
        if device_rng:
            device_rng.set_rng_state(state['device_rng'])
        history = state['history']
        matrix = state['matrix'].numpy()
        print(f'Resuming after epoch {len(history)}', flush=True)
        del state
    for epoch in range(len(history) + 1, args.epochs + 1):
        start = time.perf_counter()
        tl, ta, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        vl, va, matrix = run_epoch(model, test_loader, criterion, device)
        row = dict(epoch=epoch, train_loss=tl, train_accuracy=ta, test_loss=vl, test_accuracy=va, seconds=round(time.perf_counter()-start, 3))
        history.append(row)
        assert matrix.sum() == len(test)
        if args.checkpoint:
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            pending = args.checkpoint.with_suffix(args.checkpoint.suffix + '.tmp')
            torch.save({
                'config': config, 'history': history, 'matrix': torch.from_numpy(matrix),
                'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'loader_rng': generator.get_state(), 'torch_rng': torch.get_rng_state(),
                'device_rng': device_rng.get_rng_state() if device_rng else None,
            }, pending)
            pending.replace(args.checkpoint)
        print(f'Epoch {epoch:02d}/{args.epochs:02d} | train loss={tl:.4f}, acc={ta:.4f} | test loss={vl:.4f}, acc={va:.4f} | {row["seconds"]:.2f}s', flush=True)
    save_results(output, history, matrix, args.smoke)
    (output / 'config.json').write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
    if args.save_model:
        torch.save(model.state_dict(), output / 'model.pth')
    print(f'Completed: {output.name}', flush=True)

if __name__ == '__main__':
    main()
