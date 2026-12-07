"""Plot saved measurements."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from prepare import ROOT, read_jsonl


def main():
    destination = ROOT / "figures"
    destination.mkdir(exist_ok=True)
    metrics = json.loads((ROOT / "results/test_metrics.json").read_text())["metrics"]
    names = ["copy", "bart_raw", "bart_filtered", "llama", "gemma"]
    labels = ["copy", "bart raw", "bart filtered", "llama", "gemma"]
    colors = ["#828282", "#35618d", "#b87527", "#39745b", "#805a91"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.7), layout="constrained")
    for axis, metric, label in zip(axes, ["chrf_pp", "modern_percent"], ["reference chrF++", "classified modern (%)"]):
        values = [metrics[n]["all"][metric] for n in names]
        bars = axis.bar(labels, values, color=colors, width=0.64)
        axis.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        axis.set_ylim(0, 100)
        axis.set_ylabel(label)
        axis.tick_params(axis="x", labelsize=8)
    fig.savefig(destination / "test_metrics.png", dpi=220)
    fig.savefig(destination / "test_metrics.pdf", metadata={"Creator": "", "Producer": ""})
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(8.4, 2.4), layout="constrained")
    for name, label, color in zip(names[1:3], labels[1:3], colors[1:3]):
        records = [r for r in read_jsonl(ROOT / f"results/{name}_training.jsonl") if "dev_loss" in r]
        axis.plot([r["step"] for r in records], [r["dev_loss"] for r in records], "o-", label=label, color=color)
    axis.set_xlabel("optimizer updates")
    axis.set_ylabel("validation token loss")
    axis.set_xticks([250, 500, 750, 1000])
    axis.legend(frameon=False)
    fig.savefig(destination / "validation_loss.png", dpi=220)
    fig.savefig(destination / "validation_loss.pdf", metadata={"Creator": "", "Producer": ""})
    plt.close(fig)


if __name__ == "__main__":
    main()
