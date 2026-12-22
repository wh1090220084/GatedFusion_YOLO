"""Bootstrap learned vs bypassed gating, or learned gating in two paired runs if given a reference CSV."""
import csv
import sys
from pathlib import Path

import numpy as np

path = Path(sys.argv[1])
with path.open() as f:
    rows = list(csv.DictReader(f))
reference = None
if len(sys.argv) == 3:
    with Path(sys.argv[2]).open() as f:
        reference = list(csv.DictReader(f))
    for original, masked in zip(reference, rows):
        if original["condition"] in ("clean", "shift8"):
            assert original == masked
    assert len(reference) == len(rows)
images = sorted({r["image"] for r in rows})
assert len(images) == int(path.stem.split("_")[-1])
idx = np.random.default_rng(42).integers(len(images), size=(5000, len(images)))
lines = []
for cond, title in zip(("clean", "no_rgb", "no_ir", "shift8"), ("Clean", "RGB zero", "IR zero", "IR shifted")):
    scores = []
    sources = [(rows, "learned"), (reference, "learned") if reference is not None else (rows, "identity")]
    for source, mode in sources:
        group = sorted((r for r in source if r["condition"] == cond and r["gate"] == mode), key=lambda r: r["image"])
        assert [r["image"] for r in group] == images
        counts = np.array([[int(r[k]) for k in ("gt", "pred", "tp")] for r in group])
        assert (counts[:, :2] >= counts[:, 2:]).all()
        gt, pred, tp = counts.sum(0)
        g, p, t = counts[idx].sum(1).T
        scores.append((200 * tp / (gt + pred), 200 * t / (g + p)))
        print(cond, mode, gt, pred, tp, round(100 * tp / pred, 2), round(100 * tp / gt, 2))
    (a, x), (b, y) = scores
    lo, hi = np.quantile(x - y, [0.025, 0.975])
    lines.append(f"{title} & {a:.2f} & {b:.2f} & {a-b:+.2f} & [{lo:+.2f}, {hi:+.2f}] " + r"\\")
print(*lines, sep="\n")
Path("paper", path.stem + ("_vs_raw" if reference else "") + ".tex").write_text("\n".join(lines) + "\n")
