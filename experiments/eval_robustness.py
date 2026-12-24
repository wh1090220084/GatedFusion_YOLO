"""Robustness evaluation under missing / corrupted modalities on the DroneVehicle val split.

Conditions:
    full       : both RGB and IR
    no_ir      : IR channels zeroed (RGB only at test time)
    no_rgb     : RGB channels zeroed (IR only at test time)
    noise_rgb  : RGB channels + N(0, 0.15) Gaussian noise
    noise_ir   : IR channels + N(0, 0.15) Gaussian noise
"""

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO

CONDS = ["full", "no_ir", "no_rgb", "noise_rgb", "noise_ir"]
MODELS = [
    ("gated_v1", "runs/obb/mm_obb_n_640/weights/best.pt", "datasets/DroneVehicle/data.yaml"),
    ("diffgated_v2", "runs/obb/obb_n_640-7/weights/best.pt", "datasets/DroneVehicle/data.yaml"),
]


def _make_patch(cond: str):
    def patch(x):
        if cond == "full":
            return x
        x = x.clone()
        if cond == "no_ir":
            x.chunk(2, 1)[1].zero_()
        elif cond == "no_rgb":
            x.chunk(2, 1)[0].zero_()
        elif cond == "shift8":
            x[:, 3:6] = torch.nn.functional.pad(x[:, 3:6, :, :-8], (8, 0))
        elif cond == "shift_y8":
            x[:, 3:6] = torch.nn.functional.pad(x[:, 3:6], (0, 0, 8, -8))
        elif cond in ("patch_rgb", "patch_ir", "contrast_rgb", "contrast_ir"):
            stream = x[:, :3] if cond.endswith("rgb") else x[:, 3:]
            if cond.startswith("patch"):
                h, w = x.shape[-2:]
                stream[:, :, h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 0
            else:
                stream.sub_(0.5).mul_(0.1).add_(0.5)
        elif cond == "noise_rgb":
            x[:, 0:3] = (x[:, 0:3] + 0.15 * torch.randn_like(x[:, 0:3])).clamp(0, 1)
        elif cond == "noise_ir":
            x[:, 3:6] = (x[:, 3:6] + 0.15 * torch.randn_like(x[:, 3:6])).clamp(0, 1)
        else:
            raise ValueError(cond)
        return x

    return patch


def run_one(name, weight, data, cond, split, batch, workers) -> dict:
    model = YOLO(str(ROOT / weight))
    inner = model.model
    targets = [inner]
    if cond in ("no_rgb_masked", "no_ir_masked"):
        assert type(inner.model[12]).__name__ == "DiffGatedFusion"
        targets.append(inner.model[12])
    patch = _make_patch(cond.split("_masked")[0])
    calls = set()

    def pre_hook(mod, args):
        calls.add(type(mod))
        return (patch(args[0]),) + args[1:]

    def check_input(validator):
        assert calls == {type(target) for target in targets}, "A perturbation hook did not run"

    model.add_callback("on_val_batch_start", lambda validator: calls.clear())
    model.add_callback("on_val_batch_end", check_input)
    handles = [target.register_forward_pre_hook(pre_hook) for target in targets]
    r = model.val(
        data=str(ROOT / data), split=split, imgsz=640, batch=batch, workers=workers, plots=False, device=0,
        project=str(ROOT / "runs/eval"), name=f"robust_{name}_{cond}_{split}", exist_ok=True, verbose=False,
    )
    rd = {k: float(v) for k, v in r.results_dict.items()}
    for handle in handles:
        handle.remove()
    print(f"[{name}/{cond}] " + ", ".join(f"{k.split('/')[-1]}={v:.4f}" for k, v in rd.items()), flush=True)
    return {"name": name, "cond": cond, "split": split, "results_dict": rd}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="experiments/results/robustness.json")
    ap.add_argument("--conds", nargs="+", default=CONDS)
    args = ap.parse_args()
    out = []
    for name, weight, data in MODELS:
        for cond in args.conds:
            out.append(run_one(name, weight, data, cond, args.split, args.batch, args.workers))
    p = ROOT / args.out
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
