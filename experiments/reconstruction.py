"""Run the two reconstruction ablations sequentially against a completed Concat reference."""

import json
import subprocess
import sys
from pathlib import Path

import yaml

from experiments.eval_models import main as validate
from experiments.eval_robustness import run_one

ROOT = Path(__file__).resolve().parents[1]


def configure(name):
    """Change only layer 14 while preserving the feature indices consumed by the neck."""
    model = yaml.safe_load((ROOT / "ultralytics/cfg/models/26/yolo26-mm-diffgated-obb.yaml").read_text("utf-8"))
    layer = model["backbone"][14]
    assert layer == [[-1, 0], 1, "SRReconGate", [96, 0.5]]
    if name == "A2":
        model["backbone"][14] = [-1, 1, "nn.Identity", []]
    else:
        assert name == "A3"
        layer[-1].append(0)
    path = ROOT / f"runs/ablation/yolo26-{name}-obb.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")
    return path


if __name__ == "__main__":
    source = Path(sys.argv[1]).resolve()
    data = source / "datasets/DroneVehicle/data.yaml"
    weights = {"A0": source / "runs/obb/obb_n_640-14/weights/best.pt"}
    for name in ("A2", "A3"):
        folder = ROOT / "runs/ablation" / name
        if folder.exists():
            raise FileExistsError(folder)
        subprocess.run(
            [sys.executable, "-u", "-m", "experiments.run_exp", "--model", str(configure(name)), "--data", str(data),
             "--name", name, "--project", "runs/ablation", "--workers", "4"],
            cwd=ROOT, check=True,
        )
        weights[name] = folder / "weights/best.pt"
    results = ROOT / "experiments/results"
    for name, weight in weights.items():
        rows = [run_one(name, weight, data, cond, "val", 32, 0) for cond in ("full", "no_rgb", "no_ir", "shift8")]
        (results / f"robust_{name}.json").write_text(json.dumps(rows, indent=2))
        validate(["--split", "test", "--workers", "0", "--out", str(results / "recon_test.json"),
                  f"{name}={weight}::{data}"])
