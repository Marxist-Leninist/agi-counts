#!/usr/bin/env python3
"""Render saved accuracy curves only; this script never loads or runs a model."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", type=Path, default=Path(__file__).with_name("curve-data.json"))
parser.add_argument("--output", type=Path, default=Path(__file__).parent)
args = parser.parse_args()
data = json.loads(args.data.read_text())
assert data["test_scores_included"] is False
args.output.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "svg.hashsalt": "counts-binding-curves-v1"})
fig, axes = plt.subplots(3, 2, figsize=(11.6, 9.2), sharex=True, sharey=True)
train_color, dev_color = "#17617d", "#bc5722"
selected = {(s, m): u for s, m, u in data["selected"]}
for row, seed in enumerate((11, 22, 33)):
    for col, mode in enumerate(("pointer_alone", "hybrid")):
        ax = axes[row, col]
        values = sorted([v for v in data["rows"] if v[0] == seed and v[1] == col], key=lambda v: v[2])
        assert len(values) == 32
        xs = [v[2] for v in values]
        train = [100*v[3]/256 for v in values]
        dev = [100*v[4]/256 for v in values]
        ax.plot(xs, train, color=train_color, linewidth=1.8)
        ax.plot(xs, dev, color=dev_color, linewidth=1.8)
        chosen = selected[(seed, mode)]
        item = next(v for v in values if v[2] == chosen)
        ax.axvline(chosen, color="#67717a", linestyle=":", linewidth=1)
        ax.scatter([chosen], [100*item[4]/256], s=42, marker="D", color="#202831", zorder=5)
        ax.text(.98, .91, f"Selected update {chosen:,}", transform=ax.transAxes,
                ha="right", va="top", fontsize=9, color="#39434a")
        ax.set_ylim(-2, 106)
        ax.set_xlim(0, 4160)
        ax.set_xticks([0, 1024, 2048, 3072, 4096], ["0", "1,024", "2,048", "3,072", "4,096"])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.grid(axis="y", color="#dce2e6", linewidth=.7)
        ax.set_axisbelow(True)
        if col == 0:
            ax.set_ylabel(f"Seed {seed}\nAccuracy (%)")
        if row == 0:
            ax.set_title("Pointer trained alone" if col == 0 else "Pointer trained with native Counts", pad=12, fontsize=12)
        if row == 2:
            ax.set_xlabel("Optimizer updates")
fig.suptitle("Native-token binding: training and development accuracy", fontsize=16, x=.5, y=.985)
fig.legend(handles=[Line2D([0], [0], color=train_color, lw=2, label="Training probe (256 cases)"),
                    Line2D([0], [0], color=dev_color, lw=2, label="Development (256 cases)"),
                    Line2D([0], [0], marker="D", color="#202831", lw=0, label="Selected checkpoint")],
           loc="upper center", bbox_to_anchor=(.5, .955), ncol=3, frameon=False)
fig.text(.07, .063, "Selection uses the development combined index, subject to at least 95% training-probe accuracy.", fontsize=9)
fig.text(.07, .043, "All six models completed 4,096 updates. Test scores are not shown. Curves report updates, not elapsed wall time.", fontsize=9)
fig.text(.07, .023, "Saved evidence only; native Counts stayed frozen. See curve-data.json for source hashes and separate timing metadata.", fontsize=8.5, color="#4c5861")
fig.subplots_adjust(left=.085, right=.98, top=.865, bottom=.125, wspace=.11, hspace=.26)
fig.savefig(args.output/"training-development-curves.svg", metadata={"Date": None})
fig.savefig(args.output/"training-development-curves.png", dpi=170)
print("Rendered six saved training/development curves.")
