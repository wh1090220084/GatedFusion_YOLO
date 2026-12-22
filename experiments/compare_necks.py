"""Evaluate both frozen checkpoints with the same validator after training finishes."""
import csv
import sys
from pathlib import Path

from experiments.eval_models import main as validate
from experiments.paired import evaluate

if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    runs = ["obb_n_640-14", "obb_n_640_wfuse"]
    items = []
    for run in runs:
        folder = root / "runs/obb" / run
        with (folder / "results.csv").open() as f:
            epochs = [int(row["epoch"]) for row in csv.DictReader(f)]
        if epochs != list(range(1, 201)):
            raise SystemExit(f"{run} incomplete at epoch {epochs[-1]} of 200")
        items.append(f"{run}={folder / 'weights/best.pt'}::{root / 'datasets/DroneVehicle/data.yaml'}")
    validate(["--split", "test", "--out", "experiments/results/neck_test.json", "--workers", "0", *items])
    evaluate(root, runs[1], 256)
