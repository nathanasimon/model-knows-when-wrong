"""Compute abstention metrics from probe scores.

The idea: instead of trying to fix wrong answers, just refuse to answer
when the probe says the model will be wrong. Compute precision, recall,
accuracy-when-answering, and coverage at various thresholds.
"""

import json
import os
import numpy as np

RESULTS_BASE = os.path.join(os.path.dirname(__file__), "..", "results", "scaled_intervention", "qwen3_8b")

def load_json(path):
    with open(path) as f:
        return json.load(f)

def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

def compute_abstention_metrics(items, threshold):
    """At a given threshold, compute metrics for abstain-when-probe-fires."""
    fires = [it for it in items if it["p_fail"] >= threshold]
    quiet = [it for it in items if it["p_fail"] < threshold]

    n = len(items)
    n_fires = len(fires)
    n_quiet = len(quiet)

    # Among items where probe fires (we'd abstain):
    # True positives: probe fires AND baseline was wrong (good abstention)
    # False positives: probe fires AND baseline was correct (unnecessary abstention)
    tp = sum(1 for it in fires if not it["baseline_correct"])
    fp = sum(1 for it in fires if it["baseline_correct"])

    # Among items where probe is quiet (we'd answer):
    # True negatives: quiet AND baseline correct (good answer)
    # False negatives: quiet AND baseline wrong (missed failure)
    tn = sum(1 for it in quiet if it["baseline_correct"])
    fn = sum(1 for it in quiet if not it["baseline_correct"])

    # Precision: of items we abstain on, how many were actually wrong?
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    # Recall: of all wrong answers, how many did we catch?
    total_wrong = tp + fn
    recall = tp / total_wrong if total_wrong > 0 else 0
    # Coverage: fraction of items we actually answer
    coverage = n_quiet / n if n > 0 else 0
    # Accuracy-when-answering: among items we serve, how many are correct?
    acc_when_answering = tn / n_quiet if n_quiet > 0 else 0
    # Baseline accuracy (no abstention)
    baseline_acc = (tp + tn) / n  # wait, that's not right
    # Actually: baseline correct = tn + fp (correct items are TN + FP)
    baseline_acc = sum(1 for it in items if it["baseline_correct"]) / n
    # Abstention rate
    abstention_rate = n_fires / n

    # F1
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    return {
        "threshold": threshold,
        "n_total": n,
        "n_abstain": n_fires,
        "n_answer": n_quiet,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "coverage": round(coverage, 4),
        "abstention_rate": round(abstention_rate, 4),
        "baseline_accuracy": round(baseline_acc, 4),
        "accuracy_when_answering": round(acc_when_answering, 4),
        "accuracy_lift": round(acc_when_answering - baseline_acc, 4),
    }


def analyze_benchmark(benchmark):
    results_dir = os.path.join(RESULTS_BASE, benchmark)
    interventions = load_json(os.path.join(results_dir, "interventions.json"))
    probe_results = load_json(os.path.join(results_dir, "probe_results.json"))

    print(f"\n{'='*70}")
    print(f"  ABSTENTION ANALYSIS: {benchmark.upper()}")
    print(f"{'='*70}")

    n = len(interventions)
    n_correct = sum(1 for it in interventions if it["baseline_correct"])
    n_wrong = n - n_correct
    baseline_acc = n_correct / n
    print(f"  Items: {n}, Correct: {n_correct}, Wrong: {n_wrong}")
    print(f"  Baseline accuracy: {baseline_acc:.1%}")
    print(f"  Best probe layer: L{probe_results['best_layer']}")
    print(f"  Probe test accuracy: {probe_results['test_probe_accuracy']:.1%}")

    # p_fail distribution
    p_fails = [it["p_fail"] for it in interventions]
    print(f"\n  p_fail distribution:")
    print(f"    min={min(p_fails):.3f} max={max(p_fails):.3f} "
          f"mean={np.mean(p_fails):.3f} median={np.median(p_fails):.3f}")

    # Sweep thresholds
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    sweep = []

    print(f"\n  {'thresh':>6} {'abstain':>7} {'answer':>6} {'prec':>6} {'recall':>6} "
          f"{'F1':>6} {'coverage':>8} {'acc_ans':>7} {'lift':>6}")
    print(f"  {'-'*64}")

    for t in thresholds:
        m = compute_abstention_metrics(interventions, t)
        sweep.append(m)
        print(f"  {t:>6.2f} {m['n_abstain']:>7} {m['n_answer']:>6} "
              f"{m['precision']:>6.1%} {m['recall']:>6.1%} {m['f1']:>6.3f} "
              f"{m['coverage']:>8.1%} {m['accuracy_when_answering']:>7.1%} "
              f"{m['accuracy_lift']:>+6.1%}")

    # Find best operating points
    # Best F1
    best_f1 = max(sweep, key=lambda m: m["f1"])
    # Best accuracy-when-answering with >= 50% coverage
    viable = [m for m in sweep if m["coverage"] >= 0.50]
    best_viable = max(viable, key=lambda m: m["accuracy_when_answering"]) if viable else None
    # 90%+ precision point
    high_prec = [m for m in sweep if m["precision"] >= 0.90]
    best_high_prec = max(high_prec, key=lambda m: m["recall"]) if high_prec else None

    print(f"\n  Key operating points:")
    print(f"    Best F1: t={best_f1['threshold']} → F1={best_f1['f1']:.3f}, "
          f"acc_when_answering={best_f1['accuracy_when_answering']:.1%}, "
          f"coverage={best_f1['coverage']:.1%}")
    if best_viable:
        print(f"    Best acc (≥50% coverage): t={best_viable['threshold']} → "
              f"acc={best_viable['accuracy_when_answering']:.1%}, "
              f"coverage={best_viable['coverage']:.1%}")
    if best_high_prec:
        print(f"    High precision (≥90%): t={best_high_prec['threshold']} → "
              f"prec={best_high_prec['precision']:.1%}, recall={best_high_prec['recall']:.1%}, "
              f"coverage={best_high_prec['coverage']:.1%}")

    return {
        "benchmark": benchmark,
        "n": n,
        "n_correct": n_correct,
        "n_wrong": n_wrong,
        "baseline_accuracy": round(baseline_acc, 4),
        "probe_layer": probe_results["best_layer"],
        "probe_test_accuracy": probe_results["test_probe_accuracy"],
        "threshold_sweep": sweep,
        "best_f1": best_f1,
        "best_viable": best_viable,
        "best_high_prec": best_high_prec,
    }


def main():
    all_results = {}
    for bench in ["gsm8k", "mmlu"]:
        all_results[bench] = analyze_benchmark(bench)

    save_json(all_results, os.path.join(os.path.dirname(__file__), "abstention_results.json"))
    print(f"\n  Saved: paper_abstention/abstention_results.json")


if __name__ == "__main__":
    main()
