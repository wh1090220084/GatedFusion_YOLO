"""Paired, fixed-threshold interventions on a frozen DroneVehicle model."""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics import YOLO
from ultralytics.utils.metrics import batch_probiou
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import xyxyxyxy2xywhr


@torch.inference_mode()
def evaluate(root, run, count, mask_missing=False):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    weight = root / "runs/obb" / run / "weights/best.pt"
    net = YOLO(weight).model.float().eval()
    gate = net.model[14]
    assert type(gate).__name__ == "SRReconGate"
    data = root / "datasets/DroneVehicle/OBBCrop"
    paths = sorted((data / "images/val").glob("*.jpg"))
    sample = np.random.default_rng(42).choice(paths, count, replace=False)
    print(len(paths), hashlib.sha256(weight.read_bytes()).hexdigest(), flush=True)
    prefix = "paired"
    if mask_missing:
        # Mirror feature dropout for the zeroed RGB and IR inputs. The raw targets stay zero.
        def mask_streams(module, args, output):
            output = output.clone()
            half = output.shape[1] // 2
            output[1, :half] = 0
            output[2, half:] = 0
            return output

        assert type(net.model[11]).__name__ == "Concat"
        net.model[11].register_forward_hook(mask_streams)
        prefix = "masked"
    out = Path("experiments/results") / f"{prefix}_{run}_{count}.csv"
    with out.open("w") as f:
        print("image,condition,gate,gt,pred,tp", file=f)
        for i, path in enumerate(sample):
            rgb, ir = [cv2.imread(str(p)) for p in (path, data / "image/val" / path.name)]
            assert rgb.shape == ir.shape
            h, w = rgb.shape[:2]
            size = np.ceil(np.array([w, h]) * (640 / max(h, w))).astype(int)
            offset = (640 - size) // 2
            a, b = [torch.from_numpy(cv2.resize(im, tuple(size))).permute(2, 0, 1).float() / 255 for im in (rgb, ir)]
            x = torch.full((4, 6, 640, 640), 114 / 255)
            left, top = offset
            x[:, :, top:top + size[1], left:left + size[0]] = torch.cat((a, b))
            x[1, :3] = 0
            x[2, 3:] = 0
            x[3, 3:, :, 8:] = x[0, 3:, :, :-8]
            x[3, 3:, :, :8] = 0
            label = data / "labels/val" / (path.stem + ".txt")
            y = np.fromstring(label.read_text(), sep=" ").reshape(-1, 9)
            boxes = xyxyxyxy2xywhr((y[:, 1:].reshape(-1, 4, 2) * size + offset).astype("float32"))
            for mode in ("learned", "identity"):
                if mode == "identity":
                    handle = gate.register_forward_hook(lambda m, args, result: args[0][0])
                pred = net(x)[0]
                if mode == "identity":
                    handle.remove()
                pred = non_max_suppression(pred, 0.25, 0.7, nc=5, rotated=True)
                for cond, p in zip(("clean", "no_rgb", "no_ir", "shift8"), pred):

                    tp = 0
                    if len(p) and len(y):
                        sim = batch_probiou(p[:, [0, 1, 2, 3, 6]], torch.from_numpy(boxes)).numpy()
                        sim[p[:, 5:6].numpy() != y[:, 0]] = 0
                        for k in p[:, 4].argsort(descending=True).numpy():
                            row = sim[k]
                            j = row.argmax()
                            if row[j] >= 0.5:
                                tp += 1
                                sim[:, j] = 0
                    print(path.name, cond, mode, len(y), len(p), tp, sep=",", file=f)
            if i % 32 == 0:
                f.flush()
                print(i + 1, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run")
    parser.add_argument("count", type=int)
    parser.add_argument("--mask-missing", action="store_true", help="Zero the missing stream before P3 fusion.")
    evaluate(**vars(parser.parse_args()))
