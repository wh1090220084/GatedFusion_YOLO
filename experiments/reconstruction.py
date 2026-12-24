"""Run reconstruction ablations, or compare input and feature dropout with --availability."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import yaml

from experiments.eval_models import main as validate
from experiments.eval_robustness import run_one

ROOT = Path(__file__).resolve().parents[1]


def configure(name):
    """Keep neck indices fixed across the reconstruction and modality dropout comparisons."""
    model = yaml.safe_load((ROOT / "ultralytics/cfg/models/26/yolo26-mm-diffgated-obb.yaml").read_text("utf-8"))
    layer = model["backbone"][14]
    assert layer == [[-1, 0], 1, "SRReconGate", [96, 0.5]]
    if name in ("A2", "A4", "A5", "A5_mask"):
        model["backbone"][14] = [-1, 1, "nn.Identity", []]
    elif name == "A3":
        layer[-1].append(0)
    if name in ("A4", "A4_recon"):
        stem, fusion = model["backbone"][0], model["backbone"][12]
        assert stem[2] == "nn.Identity" and fusion[2] == "DiffGatedFusion"
        stem[2:] = ["ModalityDropout", [fusion[3][1]]]
        fusion[3][1] = 0.0
    if name in ("A5", "A5_mask"):
        backbone = model["backbone"]
        backbone[0][2:] = ["SensorCorruption", []]
        backbone[11] = [[6, 10, 0], 1, "ReliabilityConcat", [name == "A5"]]
        backbone[12][3][1] = 0.0
    path = ROOT / f"runs/ablation/yolo26-{name}-obb.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(model, sort_keys=False), encoding="utf-8")
    return path


def evaluate_conditions(name, weight, data, conditions, output):
    """Persist each completed validation pass before starting the next condition."""
    rows = []
    for condition in conditions:
        rows.append(run_one(name, weight, data, condition, "val", 32, 0))
        output.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--reliability", action="store_true", help="Compare local weighting against outage masking.")
    group.add_argument("--availability", action="store_true", help="Use existing A0 and A2 as feature-dropout controls.")
    args = parser.parse_args()
    source = args.source.resolve()
    data = source / "datasets/DroneVehicle/data.yaml"
    results = ROOT / "experiments/results"
    results.mkdir(exist_ok=True)
    controls = {"A0": source / "runs/obb/obb_n_640-14/weights/best.pt"}
    conditions = ("full", "no_rgb", "no_ir", "shift8")
    runs = ("A2", "A3")
    test_file = results / "recon_test.json"
    prefix = "robust"
    if args.reliability:
        prefix = "reliability"
        controls = {name: ROOT / f"runs/ablation/{name}/weights/best.pt" for name in ("A2", "A4")}
        conditions += ("patch_rgb", "patch_ir", "contrast_rgb", "contrast_ir", "shift_y8")
        runs = ("A5", "A5_mask")
        test_file = results / "reliability_test.json"
    if args.availability:
        prefix = "availability"
        controls["A2"] = ROOT / "runs/ablation/A2/weights/best.pt"
        conditions += ("no_rgb_masked", "no_ir_masked")
        runs = ("A4", "A4_recon")
        test_file = results / "availability_test.json"

    order = (*runs, *controls) if args.reliability else (*controls, *runs)
    for name in order:
        if name in controls:
            weight = controls[name]
        else:
            folder = ROOT / "runs/ablation" / name
            if folder.exists():
                raise FileExistsError(folder)
            subprocess.run(
                [
                    sys.executable, "-u", "-m", "experiments.run_exp", "--model", str(configure(name)),
                    "--data", str(data), "--name", name, "--project", "runs/ablation", "--workers", "4",
                ],
                cwd=ROOT, check=True,
            )
            weight = folder / "weights/best.pt"
        if args.availability and name in controls:
            evaluate_conditions(name, weight, data, conditions[-2:], results / f"masked_{name}.json")
            continue
        evaluate_conditions(name, weight, data, conditions, results / f"{prefix}_{name}.json")
        if args.reliability and name in controls:
            continue
        validate(["--split", "test", "--workers", "0", "--out", str(test_file), f"{name}={weight}::{data}"])
