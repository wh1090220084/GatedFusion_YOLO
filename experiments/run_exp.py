"""Parameterized training entry point used for the paper experiments.

Example (from the repository root):
    python experiments/run_exp.py --model ultralytics/cfg/models/26/yolo26-mm-diffgated-obb.yaml \
        --data datasets/DroneVehicle/data.yaml --name paper-dg-seed42 --epochs 200 --seed 42
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (ROOT / path)


def _summarize(save_dir: Path) -> dict:
    rc = save_dir / "results.csv"
    out = {"save_dir": str(save_dir)}
    if rc.exists():
        rows = list(csv.DictReader(open(rc, encoding="utf-8")))
        if rows:
            def f(r, k):
                try:
                    return float(r[k])
                except Exception:
                    return float("nan")
            key = "metrics/mAP50-95(B)"
            best = max(rows, key=lambda r: f(r, key))
            out.update(
                epochs_done=len(rows),
                best_epoch=int(float(best["epoch"])),
                best={k.split("/")[-1]: f(best, k) for k in (
                    "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")},
                last={k.split("/")[-1]: f(rows[-1], k) for k in (
                    "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)")},
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--project", default="runs/paper")
    args = ap.parse_args()

    t0 = time.time()
    model = YOLO(str(_resolve(args.model)))
    model.train(
        data=str(_resolve(args.data)),
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        imgsz=args.imgsz,
        seed=args.seed,
        device=args.device,
        workers=args.workers,
        amp=True,
        name=args.name,
        project=str(_resolve(args.project)),
        exist_ok=True,
    )
    save_dir = Path(getattr(model.trainer, "save_dir", _resolve(args.project) / args.name))
    info = _summarize(save_dir)
    info.update(model=args.model, data=args.data, seed=args.seed, epochs=args.epochs,
                batch=args.batch, imgsz=args.imgsz, minutes=round((time.time() - t0) / 60, 1))
    log = ROOT / "experiments" / "results" / "train_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(info, ensure_ascii=False) + "\n")
    print("DONE_JSON " + json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
