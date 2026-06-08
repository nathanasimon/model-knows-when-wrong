"""Generate figures for the abstention paper."""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(__file__)

def load_json(path):
    with open(path) as f:
        return json.load(f)

RESULTS_BASE = os.path.join(HERE, "..", "results", "scaled_intervention", "qwen3_8b")


def fig_abstention_tradeoff():
    """Coverage vs accuracy-when-answering for both benchmarks."""
    data = load_json(os.path.join(HERE, "abstention_results.json"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, bench in zip(axes, ["gsm8k", "mmlu"]):
        d = data[bench]
        sweep = d["threshold_sweep"]
        coverages = [m["coverage"] for m in sweep]
        accs = [m["accuracy_when_answering"] for m in sweep]
        thresholds = [m["threshold"] for m in sweep]
        baseline = d["baseline_accuracy"]

        ax.plot(coverages, accs, "o-", color="#2196F3", linewidth=2, markersize=8, zorder=3)
        ax.axhline(baseline, color="gray", linestyle="--", linewidth=1.5, label=f"Baseline ({baseline:.1%})")

        # Annotate key points
        for cov, acc, t in zip(coverages, accs, thresholds):
            if t in [0.2, 0.5, 0.8, 0.95]:
                ax.annotate(f"t={t}", (cov, acc), textcoords="offset points",
                           xytext=(8, -12), fontsize=8, color="#666")

        ax.set_xlabel("Coverage (fraction of queries answered)", fontsize=12)
        ax.set_ylabel("Accuracy when answering", fontsize=12)
        ax.set_title(f"{bench.upper()}", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(0, 1.02)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Selective Prediction: Abstain When Probe Fires", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_coverage_vs_accuracy.png"), dpi=150, bbox_inches="tight")
    print("  Saved fig_coverage_vs_accuracy.png")


def fig_precision_recall():
    """Precision-recall curves for failure detection."""
    data = load_json(os.path.join(HERE, "abstention_results.json"))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, bench in zip(axes, ["gsm8k", "mmlu"]):
        d = data[bench]
        sweep = d["threshold_sweep"]
        precisions = [m["precision"] for m in sweep]
        recalls = [m["recall"] for m in sweep]
        thresholds = [m["threshold"] for m in sweep]

        ax.plot(recalls, precisions, "o-", color="#E91E63", linewidth=2, markersize=8, zorder=3)

        for p, r, t in zip(precisions, recalls, thresholds):
            if t in [0.2, 0.5, 0.8]:
                ax.annotate(f"t={t}", (r, p), textcoords="offset points",
                           xytext=(8, 8), fontsize=8, color="#666")

        ax.set_xlabel("Recall (fraction of failures caught)", fontsize=12)
        ax.set_ylabel("Precision (fraction of abstentions correct)", fontsize=12)
        ax.set_title(f"{bench.upper()}", fontsize=14, fontweight="bold")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(0, 1.02)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Failure Detection: Precision vs Recall", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_precision_recall.png"), dpi=150, bbox_inches="tight")
    print("  Saved fig_precision_recall.png")


def fig_p_fail_distribution():
    """Distribution of probe scores for correct vs wrong answers."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, bench in zip(axes, ["gsm8k", "mmlu"]):
        items = load_json(os.path.join(RESULTS_BASE, bench, "interventions.json"))
        correct_scores = [it["p_fail"] for it in items if it["baseline_correct"]]
        wrong_scores = [it["p_fail"] for it in items if not it["baseline_correct"]]

        bins = np.linspace(0, 1, 25)
        ax.hist(correct_scores, bins=bins, alpha=0.6, color="#4CAF50", label=f"Correct (n={len(correct_scores)})", density=True)
        ax.hist(wrong_scores, bins=bins, alpha=0.6, color="#F44336", label=f"Wrong (n={len(wrong_scores)})", density=True)
        ax.axvline(0.5, color="black", linestyle="--", linewidth=1, alpha=0.5, label="t=0.5")

        ax.set_xlabel("Probe score (p_fail)", fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.set_title(f"{bench.upper()}", fontsize=14, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Probe Score Distribution: Correct vs Wrong Answers", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_score_distribution.png"), dpi=150, bbox_inches="tight")
    print("  Saved fig_score_distribution.png")


def fig_layer_accuracy():
    """Probe accuracy per layer."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    for bench, color, marker in [("gsm8k", "#2196F3", "o"), ("mmlu", "#FF9800", "s")]:
        probe = load_json(os.path.join(RESULTS_BASE, bench, "probe_results.json"))
        layers = list(range(len(probe["per_layer_accuracy"])))
        accs = probe["per_layer_accuracy"]
        best = probe["best_layer"]
        ax.plot(layers, accs, f"{marker}-", color=color, linewidth=1.5, markersize=4,
                label=f"{bench.upper()} (best: L{best}, {accs[best]:.1%} CV)")

    ax.set_xlabel("Layer", fontsize=12)
    ax.set_ylabel("Cross-validation accuracy", fontsize=12)
    ax.set_title("Failure Probe Accuracy by Layer", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5)

    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "fig_layer_accuracy.png"), dpi=150, bbox_inches="tight")
    print("  Saved fig_layer_accuracy.png")


if __name__ == "__main__":
    fig_abstention_tradeoff()
    fig_precision_recall()
    fig_p_fail_distribution()
    fig_layer_accuracy()
