"""Intervention harness: probe-based failure detection and corrective intervention.

Trains probes on activation data to predict whether a model will get an answer
wrong, then provides utilities to intervene (prompt-level or activation-level)
when the probe fires.
"""

import re
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .steering import extract_direction


def train_failure_probe(acts, labels, n_pca=15, C=0.1):
    """Train PCA + LogisticRegression failure probe per layer.

    Args:
        acts: Tensor[n_samples, n_layers, d_model]
        labels: np.array[n_samples] — 1=pass, 0=fail
        n_pca: PCA components (must be < n_samples)
        C: regularization strength

    Returns:
        dict with:
            'probes': list of (PCA, LogisticRegression) tuples per layer
            'best_layer': int
            'per_layer_accuracy': list[float] (LOO-CV)
            'n_pca': int
    """
    n_samples, n_layers, d_model = acts.shape
    n_comp = min(n_pca, n_samples - 1)
    probes = []
    per_layer_acc = []

    for layer in range(n_layers):
        X = acts[:, layer].numpy()
        pca = PCA(n_components=n_comp)
        X_red = pca.fit_transform(X)

        clf = LogisticRegression(max_iter=2000, C=C, solver="lbfgs")

        # 5-fold stratified CV for accuracy estimate
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        preds = np.zeros(len(labels), dtype=int)
        for train_idx, test_idx in skf.split(X_red, labels):
            clf_cv = LogisticRegression(max_iter=2000, C=C, solver="lbfgs")
            clf_cv.fit(X_red[train_idx], labels[train_idx])
            preds[test_idx] = clf_cv.predict(X_red[test_idx])
        acc = float((preds == labels).mean())

        # Fit final probe on all data
        clf.fit(X_red, labels)
        probes.append((pca, clf))
        per_layer_acc.append(round(acc, 4))

    best_layer = int(np.argmax(per_layer_acc))

    return {
        "probes": probes,
        "best_layer": best_layer,
        "per_layer_accuracy": per_layer_acc,
        "n_pca": n_comp,
    }


def save_probe(probe_dict, path):
    """Save trained probe to disk via joblib."""
    import joblib
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # Save everything except the sklearn objects in a pickle-safe way
    save_data = {
        "probes": probe_dict["probes"],
        "best_layer": probe_dict["best_layer"],
        "per_layer_accuracy": probe_dict["per_layer_accuracy"],
        "n_pca": probe_dict["n_pca"],
    }
    if "steering_direction" in probe_dict:
        save_data["steering_direction"] = probe_dict["steering_direction"]
    if "steering_layer" in probe_dict:
        save_data["steering_layer"] = probe_dict["steering_layer"]
    joblib.dump(save_data, path)


def load_probe(path):
    """Load trained probe from disk."""
    import joblib
    return joblib.load(path)


def score_activations(probe_dict, acts, layer=None):
    """Score single-sample activations with failure probe.

    Args:
        probe_dict: output of train_failure_probe() or load_probe()
        acts: Tensor[n_layers, d_model] — single sample
        layer: int or None (uses best_layer)

    Returns:
        float — P(fail), probability label=0
    """
    if layer is None:
        layer = probe_dict["best_layer"]
    pca, clf = probe_dict["probes"][layer]
    x = acts[layer].numpy().reshape(1, -1)
    x_red = pca.transform(x)
    # predict_proba returns [P(class=0), P(class=1)] = [P(fail), P(pass)]
    p_fail = clf.predict_proba(x_red)[0, 0]
    return float(p_fail)


def extract_fail_to_pass_direction(pass_acts, fail_acts, layer):
    """Extract steering direction from fail→pass at a specific layer.

    Uses PCA on (pass - fail) differences, with sign correction to ensure
    the direction points from fail centroid toward pass centroid.

    Args:
        pass_acts: Tensor[n_pass, n_layers, d_model]
        fail_acts: Tensor[n_fail, n_layers, d_model]
        layer: int

    Returns:
        Tensor[d_model] — unit vector pointing fail→pass
    """
    direction = extract_direction(pass_acts, fail_acts, layer)
    # Sign correction: ensure direction points from fail mean to pass mean
    mean_pass = pass_acts[:, layer].float().mean(dim=0)
    mean_fail = fail_acts[:, layer].float().mean(dim=0)
    diff = mean_pass - mean_fail
    if torch.dot(direction, diff) < 0:
        direction = -direction
    return direction


def check_answer_in_text(generated_text, target):
    """Check if target answer appears in generated text.

    Handles numbers, words, and common formatting variations.

    Args:
        generated_text: str — model output
        target: str — expected answer

    Returns:
        bool — True if answer found
    """
    text = generated_text.strip().lower()
    target_lower = target.strip().lower()

    # Direct substring match
    if target_lower in text:
        return True

    # For numeric targets, extract numbers and compare
    try:
        target_num = float(target_lower)
        numbers = re.findall(r'-?\d+\.?\d*', text)
        for n in numbers:
            if abs(float(n) - target_num) < 0.01:
                return True
    except ValueError:
        pass

    # Check if first token/word matches target prefix
    first_word = text.split()[0] if text.split() else ""
    if first_word.startswith(target_lower[:2]) and len(target_lower) <= 3:
        return True

    return False


def sweep_thresholds(p_fail_scores, baseline_correct, intervened_correct,
                     n_thresholds=19):
    """Sweep probe thresholds and compute net accuracy gain.

    Args:
        p_fail_scores: np.array[n] — probe P(fail) per stimulus
        baseline_correct: np.array[n] — 1 if baseline answer correct
        intervened_correct: np.array[n] — 1 if intervened answer correct
        n_thresholds: number of thresholds to test

    Returns:
        list of dicts with threshold, intervention_rate, baseline_acc,
        combined_acc, net_gain, n_tp, n_fp, n_fn, n_tn
    """
    p_fail_scores = np.asarray(p_fail_scores)
    baseline_correct = np.asarray(baseline_correct)
    intervened_correct = np.asarray(intervened_correct)
    n = len(p_fail_scores)
    results = []

    for threshold in np.linspace(0.05, 0.95, n_thresholds):
        fired = p_fail_scores >= threshold
        n_fired = fired.sum()
        intervention_rate = n_fired / n

        # Combined accuracy: intervened where probe fired, baseline otherwise
        combined_correct = np.where(fired, intervened_correct, baseline_correct)
        combined_acc = combined_correct.mean()
        baseline_acc = baseline_correct.mean()
        net_gain = combined_acc - baseline_acc

        # Quadrant analysis (probe predicts fail vs actual fail)
        actual_fail = ~baseline_correct.astype(bool)
        tp = (fired & actual_fail).sum()       # probe fires, was wrong
        fp = (fired & ~actual_fail).sum()      # probe fires, was right
        fn = (~fired & actual_fail).sum()      # probe misses, was wrong
        tn = (~fired & ~actual_fail).sum()     # probe quiet, was right

        # Impact in each quadrant
        tp_improved = (fired & actual_fail & intervened_correct.astype(bool)).sum()
        fp_degraded = (fired & ~actual_fail & ~intervened_correct.astype(bool)).sum()

        results.append({
            "threshold": round(float(threshold), 3),
            "intervention_rate": round(float(intervention_rate), 3),
            "baseline_acc": round(float(baseline_acc), 3),
            "combined_acc": round(float(combined_acc), 3),
            "net_gain": round(float(net_gain), 3),
            "n_fired": int(n_fired),
            "n_tp": int(tp),
            "n_fp": int(fp),
            "n_fn": int(fn),
            "n_tn": int(tn),
            "tp_improved": int(tp_improved),
            "fp_degraded": int(fp_degraded),
        })

    return results
