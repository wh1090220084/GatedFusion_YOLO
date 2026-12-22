"""Evaluate trained checkpoints on a chosen split and dump metrics to JSON.

Usage (from the repository root):
    python experiments/eval_models.py --split val --out experiments/results/eval_val.json \
        "rgb=runs/obb/obb_n_640/weights/best.pt::datasets/DroneVehicle/data_rgb.yaml" \
        "ir=runs/obb/obb_n_640-5/weights/best.pt::datasets/DroneVehicle_ir/data.yaml"

Each item has the form  name=weight_path::data_yaml_path.
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO


def _resolve(p: str) -> str:
    path = Path(p)
    return str(path if path.is_absolute() else (ROOT / path))


def evaluate(name: str, weight: str, data: str, split: str, imgsz: int, batch: int, workers: int) -> dict:
    t0 = time.time()
    model = YOLO(_resolve(weight))
    metrics = model.val(
        data=_resolve(data),
        split=split,
        imgsz=imgsz,
        batch=batch,
        workers=workers,
        plots=False,
        project=str(ROOT / "runs" / "eval"),
        name=f"{name}_{split}",
        exist_ok=True,
        verbose=False,
    )
    rd = {k: float(v) for k, v in metrics.results_dict.items()}
    out = {
        "name": name,
        "weight": weight,
        "data": data,
        "split": split,
        "imgsz": imgsz,
        "results_dict": rd,
        "names": {int(k): v for k, v in metrics.names.items()},
        "maps": [float(x) for x in getattr(metrics.box, "maps", [])],
        "ap50": [float(x) for x in getattr(metrics.box, "ap50", [])] if hasattr(metrics.box, "ap50") else [],
        "speed_ms": dict(getattr(metrics, "speed", {}) or {}),
        "seconds": round(time.time() - t0, 1),
    }
    print(f"[{name}] {split}: " + ", ".join(f"{k.split('/')[-1]}={v:.4f}" for k, v in rd.items()), flush=True)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="+", help="name=weight::data")
    ap.add_argument("--split", default="val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    results = []
    for item in args.items:
        name, rest = item.split("=", 1)
        weight, data = rest.split("::", 1)
        results.append(evaluate(name, weight, data, args.split, args.imgsz, args.batch, args.workers))

    if args.out:
        out_path = Path(args.out)
        out_path = out_path if out_path.is_absolute() else ROOT / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        # merge with previous results when appending to an existing file
        old = []
        if out_path.exists():
            try:
                old = json.loads(out_path.read_text(encoding="utf-8"))
            except Exception:
                old = []
        by_name = {r["name"]: r for r in old if isinstance(r, dict) and "name" in r}
        for r in results:
            by_name[r["name"]] = r
        out_path.write_text(json.dumps(list(by_name.values()), indent=2, ensure_ascii=False), encoding="utf-8")
        print("saved", out_path)


if __name__ == "__main__":
    main()
