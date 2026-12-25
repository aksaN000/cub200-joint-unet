"""Draw results/figures/pipeline.png, the overview shown at the top of project.ipynb."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "results" / "figures" / "pipeline.png"

DATA, MODEL, EVAL = "#257de0", "#f47230", "#00b894"
steps = [
    (0.0, 1.0, DATA, "CUB-200-2011\n11,788 photos, 200 species\nmasks, boxes, parts", "2"),
    (1.0, 1.0, DATA, "Masks thresholded\nat 128: bird or not", "2.5"),
    (2.0, 1.0, DATA, "Split\ntrain 5,394 / val 600\ntest 5,794", "3.1"),
    (3.0, 1.0, DATA, "Letterbox to\n256 px (A) or 384 px (B)\ncached once", "3.2, 3.3"),
    (4.0, 1.0, DATA, "GPU augmentation\ntraining photos only\nrotate, zoom, flip, contrast", "4"),
    (4.0, 0.0, MODEL, "Encoder\nscratch U-Net (A)\nor ResNet-50 (B)", "5"),
    (3.0, 0.0, MODEL, "U-Net decoder\n(+ attention gates\nin A2, B2)", "5.3, 5.4"),
    (2.0, 0.0, MODEL, "Classifier head\nGAP + mask pooling\n-> 200 species", "5.5"),
    (1.0, 0.0, MODEL, "Joint loss\nCE + BCE + Dice\nAdamW, early stopping", "6, 7"),
    (0.0, 0.0, EVAL, "Test once\nmasks at original size\nmIoU, top-1/5, macro F1", "8 to 11"),
]

fig, ax = plt.subplots(figsize=(15, 4.6))
w, h = 0.86, 0.62
for x, y, colour, text, section in steps:
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02", fc=colour + "26", ec=colour, lw=1.4))
    ax.text(x, y + 0.04, text, ha="center", va="center", fontsize=9)
    ax.text(x + w / 2 - 0.03, y - h / 2 + 0.05, f"[{section}]", ha="right", va="bottom", fontsize=7.5, color="#555555")
for (x0, y0, *_), (x1, y1, *_) in zip(steps[:-1], steps[1:]):
    if y0 == y1:
        start, end = (x0 + w / 2 * (1 if x1 > x0 else -1), y0), (x1 - w / 2 * (1 if x1 > x0 else -1), y1)
    else:
        start, end = (x0, y0 - h / 2), (x1, y1 + h / 2)
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, color="#444444", lw=1.1))
for colour, label, x in ((DATA, "data and preprocessing", 0.0), (MODEL, "model and training", 1.6), (EVAL, "evaluation", 3.0)):
    ax.add_patch(FancyBboxPatch((x - 0.45, -0.62), 0.12, 0.08, boxstyle="square,pad=0", fc=colour + "26", ec=colour))
    ax.text(x - 0.29, -0.58, label, va="center", fontsize=9)
ax.set_xlim(-0.55, 4.55)
ax.set_ylim(-0.7, 1.4)
ax.axis("off")
plt.savefig(OUT, dpi=120, bbox_inches="tight")
print("wrote", OUT)
