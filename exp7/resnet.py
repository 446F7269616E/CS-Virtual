import argparse
from pathlib import Path

import torch

from plot import render
from training import PLANS, fit, samples


def run(plan="reference", data=Path("data"), output=Path("runs")):
    torch.set_num_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    specs = PLANS[plan]
    splits = samples(data, specs[0].size)
    folder = output / plan
    for spec in specs:
        fit(spec, splits, device, folder)
    render(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", choices=PLANS, default="reference")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("runs"))
    args = parser.parse_args()
    run(args.plan, args.data, args.output)
