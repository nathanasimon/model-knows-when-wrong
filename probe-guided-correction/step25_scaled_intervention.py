#!/usr/bin/env python
"""Step 25: Scaled intervention harness — Qwen3-8B on GSM8K + MMLU.

Scales the Step 24 proof-of-concept to a real model on real benchmarks.
Designed to run on a Vast.ai RTX 4090 instance.

Phases:
  P1 - collect:      Baseline generation + activation collection
  P2 - probe_train:  Train failure probes (CPU only)
  P3 - intervene:    Apply interventions based on probe scores
  P4 - analysis:     Threshold sweep, net benefit, breakdown
  P5 - figures:      Visualization

Usage:
    python step25_scaled_intervention.py --model qwen3_8b --benchmark gsm8k --phase all
    python step25_scaled_intervention.py --model qwen3_8b --benchmark mmlu --phase collect
"""

import argparse
import gc
import json
import os
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.stdout.reconfigure(line_buffering=True)

from lib.benchmarks import (
    load_gsm8k, load_mmlu, format_benchmark_prompt,
    check_gsm8k_answer, check_mmlu_answer,
)
from lib.intervention import (
    train_failure_probe, save_probe, load_probe,
    score_activations, extract_fail_to_pass_direction,
    sweep_thresholds,
)
from lib.steering import steer_and_generate

# ─── Config ─────────────────────────────────────────────────────────────────

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results", "scaled_intervention")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

MODEL_CONFIGS = {
    "qwen3_8b": {
        "model_name": "Qwen/Qwen3-8B",
        "n_layers": 36,
        "d_model": 4096,
        "n_heads": 32,
        "batch_size": 1,
        "strip_bos": True,
        "native_tools": True,
        "env_vars": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    },
    "llama_3.1_8b": {
        "model_name": "meta-llama/Llama-3.1-8B-Instruct",
        "n_layers": 32,
        "d_model": 4096,
        "n_heads": 32,
        "batch_size": 1,
        "strip_bos": True,
        "native_tools": False,
        "env_vars": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    },
}

BENCHMARK_CONFIGS = {
    "gsm8k": {
        "max_gen_tokens": 256,
        "n_pca": 50,
        "train_frac": 0.8,
        "check_fn": "gsm8k",
    },
    "mmlu": {
        "max_gen_tokens": 30,
        "n_pca": 50,
        "train_frac": 0.8,
        "check_fn": "mmlu",
    },
}

CHUNK_SIZE = 50  # activations per chunk


def get_results_dir(model_key, benchmark):
    d = os.path.join(RESULTS_DIR, model_key, benchmark)
    os.makedirs(d, exist_ok=True)
    return d


def save_json(data, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def unload_model(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    time.sleep(2)


def check_answer(generated_text, target, benchmark):
    if benchmark == "gsm8k":
        return check_gsm8k_answer(generated_text, target)
    elif benchmark == "mmlu":
        return check_mmlu_answer(generated_text, target)
    return False


def greedy_generate(model, tokens, max_tokens=256):
    """Greedy token-by-token generation."""
    gen_parts = []
    gen_tokens = tokens.clone()
    with torch.no_grad():
        for _ in range(max_tokens):
            logits = model(gen_tokens)
            next_tok = logits[0, -1].argmax(dim=-1, keepdim=True)
            tok_str = model.to_string(next_tok)
            gen_parts.append(tok_str)
            gen_tokens = torch.cat([gen_tokens, next_tok.unsqueeze(0)], dim=-1)
            if next_tok.item() == model.tokenizer.eos_token_id:
                break
    return "".join(gen_parts)


# ─── Phase 1: Collection ────────────────────────────────────────────────────

def run_collection(model_key, benchmark):
    """Collect activations + baseline answers for all benchmark items."""
    from transformer_lens import HookedTransformer

    cfg = MODEL_CONFIGS[model_key]
    bench_cfg = BENCHMARK_CONFIGS[benchmark]
    results_dir = get_results_dir(model_key, benchmark)
    n_layers = cfg["n_layers"]
    max_tokens = bench_cfg["max_gen_tokens"]

    baseline_path = os.path.join(results_dir, "baseline.json")
    acts_dir = os.path.join(results_dir, "activations")
    os.makedirs(acts_dir, exist_ok=True)

    # Check for existing progress
    existing_results = []
    completed_ids = set()
    if os.path.exists(baseline_path):
        existing_results = load_json(baseline_path)
        completed_ids = {r["id"] for r in existing_results}
        print(f"  Resuming: {len(completed_ids)} items already done")

    # Load benchmark data
    print(f"\n{'='*60}")
    print(f"P1: Collection — {model_key} on {benchmark}")
    print(f"{'='*60}")

    if benchmark == "gsm8k":
        items = load_gsm8k(split="test")
    elif benchmark == "mmlu":
        items = load_mmlu()
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    print(f"  Loaded {len(items)} items")

    # Skip already-done items
    remaining = [item for item in items if item["id"] not in completed_ids]
    if not remaining:
        print(f"  All items already collected, skipping")
        return
    print(f"  {len(remaining)} items remaining")

    # Load model
    print(f"  Loading {cfg['model_name']}...")
    model = HookedTransformer.from_pretrained(
        cfg["model_name"], device="cuda", dtype=torch.bfloat16,
    )
    model.eval()
    tok = model.tokenizer
    print(f"  Model loaded: {n_layers} layers, d_model={cfg['d_model']}")

    results = list(existing_results)
    chunk_acts = []
    chunk_idx = len(completed_ids) // CHUNK_SIZE

    for i, item in enumerate(remaining):
        prompt = format_benchmark_prompt(tok, item, model_key, MODEL_CONFIGS)
        target = item["target"]

        # Forward pass with activation cache
        with torch.no_grad():
            tokens = model.to_tokens(prompt, prepend_bos=True)
            pos = tokens.shape[1] - 1
            hook_names = [f"blocks.{l}.hook_resid_post" for l in range(n_layers)]
            _, cache = model.run_with_cache(
                tokens,
                names_filter=lambda n, hn=hook_names: n in hn,
            )

        # Extract fork-position activations
        acts = torch.stack([
            cache[f"blocks.{l}.hook_resid_post"][0, pos]
            for l in range(n_layers)
        ]).cpu().float()  # [n_layers, d_model]
        chunk_acts.append(acts)
        del cache

        # Generate answer
        generated = greedy_generate(model, tokens, max_tokens=max_tokens)
        correct = check_answer(generated, target, benchmark)

        result = {
            "id": item["id"],
            "benchmark": benchmark,
            "target": target,
            "prompt_preview": item["prompt"][:120],
            "generated": generated[:300],
            "correct": correct,
        }
        if "subject" in item:
            result["subject"] = item["subject"]
        results.append(result)

        global_idx = len(completed_ids) + i
        if (i + 1) % 10 == 0 or i == 0:
            n_correct = sum(r["correct"] for r in results)
            print(f"    {global_idx+1}/{len(items)} "
                  f"correct={correct} target={target!r} "
                  f"running_acc={n_correct}/{len(results)} "
                  f"({n_correct/len(results):.1%}) "
                  f"gen={generated[:50]!r}")

        # Save chunk
        if len(chunk_acts) >= CHUNK_SIZE:
            chunk_tensor = torch.stack(chunk_acts)
            chunk_path = os.path.join(acts_dir, f"chunk_{chunk_idx:04d}.pt")
            torch.save(chunk_tensor, chunk_path)
            print(f"    Saved chunk {chunk_idx}: {chunk_tensor.shape}")
            chunk_acts = []
            chunk_idx += 1

            # Also checkpoint baseline results
            save_json(results, baseline_path)

        del tokens

    # Save remaining activations
    if chunk_acts:
        chunk_tensor = torch.stack(chunk_acts)
        chunk_path = os.path.join(acts_dir, f"chunk_{chunk_idx:04d}.pt")
        torch.save(chunk_tensor, chunk_path)
        print(f"    Saved final chunk {chunk_idx}: {chunk_tensor.shape}")

    save_json(results, baseline_path)

    n_correct = sum(r["correct"] for r in results)
    print(f"\n  Baseline accuracy: {n_correct}/{len(results)} ({n_correct/len(results):.1%})")
    print(f"  Saved: {baseline_path}")

    unload_model(model)


def run_collect_acts_only(model_key, benchmark):
    """Re-collect activations for all items in baseline.json (no generation).

    ~3x faster than full collection since it skips token generation.
    Clears existing activation chunks and rebuilds from scratch.
    """
    from transformer_lens import HookedTransformer

    cfg = MODEL_CONFIGS[model_key]
    results_dir = get_results_dir(model_key, benchmark)
    n_layers = cfg["n_layers"]

    baseline_path = os.path.join(results_dir, "baseline.json")
    acts_dir = os.path.join(results_dir, "activations")

    if not os.path.exists(baseline_path):
        print(f"  ERROR: No baseline.json found at {baseline_path}")
        return

    baseline = load_json(baseline_path)
    print(f"\n{'='*60}")
    print(f"P1b: Activation-only re-collection — {model_key} on {benchmark}")
    print(f"{'='*60}")
    print(f"  {len(baseline)} items in baseline")

    # Load benchmark data for prompt formatting
    if benchmark == "gsm8k":
        items = load_gsm8k(split="test")
    elif benchmark == "mmlu":
        items = load_mmlu()
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    items_by_id = {item["id"]: item for item in items}

    # Load model
    print(f"  Loading {cfg['model_name']}...")
    model = HookedTransformer.from_pretrained(
        cfg["model_name"], device="cuda", dtype=torch.bfloat16,
    )
    model.eval()
    tok = model.tokenizer

    # Clear existing chunks and rebuild
    import glob as glob_mod
    os.makedirs(acts_dir, exist_ok=True)
    for f in glob_mod.glob(os.path.join(acts_dir, "chunk_*.pt")):
        os.remove(f)

    chunk_acts = []
    chunk_idx = 0
    skipped = 0

    for i, result in enumerate(baseline):
        item = items_by_id.get(result["id"])
        if item is None:
            print(f"  WARNING: {result['id']} not in benchmark data, skipping")
            skipped += 1
            continue

        prompt = format_benchmark_prompt(tok, item, model_key, MODEL_CONFIGS)

        with torch.no_grad():
            tokens = model.to_tokens(prompt, prepend_bos=True)
            pos = tokens.shape[1] - 1
            hook_names = [f"blocks.{l}.hook_resid_post" for l in range(n_layers)]
            _, cache = model.run_with_cache(
                tokens,
                names_filter=lambda n, hn=hook_names: n in hn,
            )

        acts = torch.stack([
            cache[f"blocks.{l}.hook_resid_post"][0, pos]
            for l in range(n_layers)
        ]).cpu().float()
        chunk_acts.append(acts)
        del cache, tokens

        if (i + 1) % 50 == 0 or i == 0:
            print(f"    {i+1}/{len(baseline)} activations collected")

        if len(chunk_acts) >= CHUNK_SIZE:
            chunk_tensor = torch.stack(chunk_acts)
            chunk_path = os.path.join(acts_dir, f"chunk_{chunk_idx:04d}.pt")
            torch.save(chunk_tensor, chunk_path)
            print(f"    Saved chunk {chunk_idx}: {chunk_tensor.shape}")
            chunk_acts = []
            chunk_idx += 1

    if chunk_acts:
        chunk_tensor = torch.stack(chunk_acts)
        chunk_path = os.path.join(acts_dir, f"chunk_{chunk_idx:04d}.pt")
        torch.save(chunk_tensor, chunk_path)
        print(f"    Saved final chunk {chunk_idx}: {chunk_tensor.shape}")

    print(f"\n  Done: collected activations for {len(baseline) - skipped} items")
    unload_model(model)


# ─── Phase 2: Probe Training ────────────────────────────────────────────────

def run_probe_training(model_key, benchmark):
    """Train failure probes on collected activations."""
    cfg = MODEL_CONFIGS[model_key]
    bench_cfg = BENCHMARK_CONFIGS[benchmark]
    results_dir = get_results_dir(model_key, benchmark)
    acts_dir = os.path.join(results_dir, "activations")

    probe_path = os.path.join(results_dir, "probe.pkl")
    if os.path.exists(probe_path):
        print(f"  Probe already exists, skipping")
        return

    print(f"\n{'='*60}")
    print(f"P2: Probe Training — {model_key} on {benchmark}")
    print(f"{'='*60}")

    # Load baseline results
    baseline = load_json(os.path.join(results_dir, "baseline.json"))
    n_total = len(baseline)
    n_correct = sum(r["correct"] for r in baseline)
    print(f"  {n_total} items, {n_correct} correct ({n_correct/n_total:.1%})")

    # Load all activation chunks
    import glob
    chunk_files = sorted(glob.glob(os.path.join(acts_dir, "chunk_*.pt")))
    if not chunk_files:
        print(f"  ERROR: No activation chunks found in {acts_dir}")
        return

    all_acts = []
    for cf in chunk_files:
        chunk = torch.load(cf, map_location="cpu", weights_only=True)
        all_acts.append(chunk)
    all_acts = torch.cat(all_acts, dim=0)  # [N, n_layers, d_model]
    print(f"  Loaded activations: {all_acts.shape}")

    if all_acts.shape[0] != n_total:
        print(f"  WARNING: {all_acts.shape[0]} activations but {n_total} results. "
              f"Using min({all_acts.shape[0]}, {n_total})")
        n_use = min(all_acts.shape[0], n_total)
        all_acts = all_acts[:n_use]
        baseline = baseline[:n_use]
        n_total = n_use

    # Labels: 1=correct, 0=incorrect
    labels = np.array([int(r["correct"]) for r in baseline])

    # Train/test split (deterministic)
    rng = np.random.RandomState(42)
    indices = rng.permutation(n_total)
    n_train = int(n_total * bench_cfg["train_frac"])
    train_idx = indices[:n_train]
    test_idx = indices[n_train:]

    train_acts = all_acts[train_idx]
    train_labels = labels[train_idx]
    test_acts = all_acts[test_idx]
    test_labels = labels[test_idx]

    # Save split info
    split_info = {
        "n_total": n_total,
        "n_train": int(n_train),
        "n_test": int(len(test_idx)),
        "train_correct": int(train_labels.sum()),
        "test_correct": int(test_labels.sum()),
        "train_ids": [baseline[i]["id"] for i in train_idx],
        "test_ids": [baseline[i]["id"] for i in test_idx],
    }
    save_json(split_info, os.path.join(results_dir, "split_info.json"))
    print(f"  Train: {split_info['n_train']} ({split_info['train_correct']} correct)")
    print(f"  Test: {split_info['n_test']} ({split_info['test_correct']} correct)")

    n_train_pass = train_labels.sum()
    n_train_fail = len(train_labels) - n_train_pass
    if n_train_pass < 5 or n_train_fail < 5:
        print(f"  ERROR: Too few in one class (pass={n_train_pass}, fail={n_train_fail})")
        return

    # Train probe
    n_pca = min(bench_cfg["n_pca"], n_train - 1)
    print(f"  Training probe (PCA={n_pca}, C=0.1)...")
    probe_dict = train_failure_probe(train_acts, train_labels, n_pca=n_pca, C=0.1)
    best_layer = probe_dict["best_layer"]
    best_acc = probe_dict["per_layer_accuracy"][best_layer]
    print(f"  Best probe: L{best_layer} LOO-CV acc={best_acc:.3f}")

    # Extract steering direction
    pass_mask = train_labels == 1
    fail_mask = train_labels == 0
    steering_dir = extract_fail_to_pass_direction(
        train_acts[pass_mask], train_acts[fail_mask], best_layer
    )
    probe_dict["steering_direction"] = steering_dir
    probe_dict["steering_layer"] = best_layer

    # Score test set
    test_p_fail = []
    for i in range(len(test_acts)):
        p = score_activations(probe_dict, test_acts[i])
        test_p_fail.append(p)
    test_p_fail = np.array(test_p_fail)

    # Test accuracy at t=0.5
    test_pred_fail = (test_p_fail >= 0.5).astype(int)
    test_actual_fail = (test_labels == 0).astype(int)
    test_probe_acc = (test_pred_fail == test_actual_fail).mean()
    print(f"  Test probe accuracy (t=0.5): {test_probe_acc:.3f}")

    probe_dict["test_probe_accuracy"] = float(test_probe_acc)
    save_probe(probe_dict, probe_path)

    # Save probe training results
    probe_results = {
        "best_layer": best_layer,
        "best_loo_accuracy": best_acc,
        "test_probe_accuracy": float(test_probe_acc),
        "per_layer_accuracy": probe_dict["per_layer_accuracy"],
        "n_pca": n_pca,
    }
    save_json(probe_results, os.path.join(results_dir, "probe_results.json"))
    print(f"  Saved probe: {probe_path}")


# ─── Phase 3: Interventions ─────────────────────────────────────────────────

def run_interventions(model_key, benchmark):
    """Apply interventions on test set based on probe scores."""
    from transformer_lens import HookedTransformer

    cfg = MODEL_CONFIGS[model_key]
    bench_cfg = BENCHMARK_CONFIGS[benchmark]
    results_dir = get_results_dir(model_key, benchmark)
    max_tokens = bench_cfg["max_gen_tokens"]

    out_path = os.path.join(results_dir, "interventions.json")
    existing_results = []
    done_ids = set()
    if os.path.exists(out_path):
        existing_results = load_json(out_path)
        # Check if it looks complete (has all test items)
        split_path = os.path.join(results_dir, "split_info.json")
        if os.path.exists(split_path):
            n_test = len(load_json(split_path).get("test_ids", []))
            if len(existing_results) >= n_test:
                print(f"  Interventions already complete ({len(existing_results)}/{n_test}), skipping")
                return
        done_ids = {r["id"] for r in existing_results}
        print(f"  Resuming from checkpoint: {len(existing_results)} items done")

    print(f"\n{'='*60}")
    print(f"P3: Interventions — {model_key} on {benchmark}")
    print(f"{'='*60}")

    # Load baseline, split info, probe
    baseline = load_json(os.path.join(results_dir, "baseline.json"))
    baseline_by_id = {r["id"]: r for r in baseline}
    split_info = load_json(os.path.join(results_dir, "split_info.json"))
    test_ids = set(split_info["test_ids"])
    probe = load_probe(os.path.join(results_dir, "probe.pkl"))

    # Load benchmark data
    if benchmark == "gsm8k":
        items = load_gsm8k(split="test")
    elif benchmark == "mmlu":
        items = load_mmlu()
    items_by_id = {item["id"]: item for item in items}

    # Load test set activations for probe scoring
    import glob
    acts_dir = os.path.join(results_dir, "activations")
    chunk_files = sorted(glob.glob(os.path.join(acts_dir, "chunk_*.pt")))
    all_acts = torch.cat([
        torch.load(cf, map_location="cpu", weights_only=True)
        for cf in chunk_files
    ], dim=0)

    # Build activation index matching baseline order
    acts_by_id = {}
    for i, r in enumerate(baseline):
        if i < len(all_acts):
            acts_by_id[r["id"]] = all_acts[i]

    # Score all test items
    test_items = [items_by_id[tid] for tid in split_info["test_ids"]
                  if tid in items_by_id]
    print(f"  {len(test_items)} test items")

    # Load model
    print(f"  Loading {cfg['model_name']}...")
    model = HookedTransformer.from_pretrained(
        cfg["model_name"], device="cuda", dtype=torch.bfloat16,
    )
    model.eval()
    tok = model.tokenizer

    steering_dir = probe.get("steering_direction")
    steering_layer = probe.get("steering_layer", probe["best_layer"])

    # Calibrate steering alpha on a few training failures
    best_alpha = 1.0
    if steering_dir is not None:
        print(f"  Calibrating steering alpha...")
        train_ids = set(split_info["train_ids"])
        train_failures = [
            items_by_id[tid] for tid in split_info["train_ids"]
            if tid in items_by_id and not baseline_by_id.get(tid, {}).get("correct", True)
        ][:10]

        alpha_scores = {}
        for alpha in [0.5, 1.0, 2.0, 3.0]:
            n_fixed = 0
            for item in train_failures:
                prompt = format_benchmark_prompt(tok, item, model_key, MODEL_CONFIGS)
                gen, _ = steer_and_generate(
                    model, prompt, steering_dir, steering_layer,
                    alpha, max_tokens=max_tokens,
                )
                if check_answer(gen, item["target"], benchmark):
                    n_fixed += 1
            alpha_scores[alpha] = n_fixed

        if alpha_scores:
            best_alpha = max(alpha_scores, key=lambda a: alpha_scores[a])
            print(f"    Alpha scores: {alpha_scores}, best={best_alpha}")
            save_json({"best_alpha": best_alpha, "scores": {str(k): v for k, v in alpha_scores.items()}},
                      os.path.join(results_dir, "alpha_sweep.json"))

    # Count probe fire rate for random baseline
    p_fail_scores = []
    for item in test_items:
        acts = acts_by_id.get(item["id"])
        if acts is not None:
            p_fail_scores.append(score_activations(probe, acts))
        else:
            p_fail_scores.append(0.5)
    fire_rate = sum(1 for p in p_fail_scores if p >= 0.5) / len(p_fail_scores)
    print(f"  Probe fire rate at t=0.5: {fire_rate:.1%}")

    # Run interventions
    all_results = list(existing_results)
    remaining_items = [(i, item) for i, item in enumerate(test_items)
                       if item["id"] not in done_ids]
    if remaining_items:
        print(f"  {len(remaining_items)} items remaining out of {len(test_items)}")

    for idx, (i, item) in enumerate(remaining_items):
        bl = baseline_by_id.get(item["id"], {})
        target = item["target"]
        p_fail = p_fail_scores[i]
        probe_fires = p_fail >= 0.5

        result = {
            "id": item["id"],
            "benchmark": benchmark,
            "target": target,
            "p_fail": round(p_fail, 4),
            "baseline_correct": bl.get("correct", False),
            "baseline_generated": bl.get("generated", "")[:200],
        }
        if "subject" in item:
            result["subject"] = item["subject"]

        # --- prompt_careful ---
        if probe_fires:
            gen = generate_careful(model, tok, item, model_key, benchmark, max_tokens)
            result["prompt_careful_generated"] = gen[:200]
            result["prompt_careful_correct"] = check_answer(gen, target, benchmark)
        else:
            result["prompt_careful_generated"] = bl.get("generated", "")[:200]
            result["prompt_careful_correct"] = bl.get("correct", False)

        # --- prompt_secondchance ---
        if probe_fires:
            gen = generate_second_chance(model, tok, item, model_key, bl.get("generated", ""), max_tokens)
            result["prompt_secondchance_generated"] = gen[:200]
            result["prompt_secondchance_correct"] = check_answer(gen, target, benchmark)
        else:
            result["prompt_secondchance_generated"] = bl.get("generated", "")[:200]
            result["prompt_secondchance_correct"] = bl.get("correct", False)

        # --- steer ---
        if probe_fires and steering_dir is not None:
            prompt = format_benchmark_prompt(tok, item, model_key, MODEL_CONFIGS)
            gen, _ = steer_and_generate(
                model, prompt, steering_dir, steering_layer,
                best_alpha, max_tokens=max_tokens,
            )
            result["steer_generated"] = gen[:200]
            result["steer_correct"] = check_answer(gen, target, benchmark)
        else:
            result["steer_generated"] = bl.get("generated", "")[:200]
            result["steer_correct"] = bl.get("correct", False)

        # --- oracle ---
        gen = generate_careful(model, tok, item, model_key, benchmark, max_tokens)
        result["oracle_generated"] = gen[:200]
        result["oracle_correct"] = check_answer(gen, target, benchmark)

        # --- random ---
        if random.random() < fire_rate:
            gen = generate_careful(model, tok, item, model_key, benchmark, max_tokens)
            result["random_generated"] = gen[:200]
            result["random_correct"] = check_answer(gen, target, benchmark)
        else:
            result["random_generated"] = bl.get("generated", "")[:200]
            result["random_correct"] = bl.get("correct", False)

        all_results.append(result)

        if (idx + 1) % 20 == 0 or idx == 0:
            n_bl = sum(r["baseline_correct"] for r in all_results)
            n_pc = sum(r["prompt_careful_correct"] for r in all_results)
            n = len(all_results)
            status = "FIRED" if probe_fires else "quiet"
            print(f"    {len(all_results)}/{len(test_items)} [{status} p={p_fail:.2f}] "
                  f"bl_acc={n_bl/n:.1%} pc_acc={n_pc/n:.1%}")

        # Checkpoint every 50
        if (idx + 1) % 50 == 0:
            save_json(all_results, out_path)

    save_json(all_results, out_path)

    # Summary
    n = len(all_results)
    print(f"\n  Intervention summary ({n} test items):")
    for strategy in ["baseline", "prompt_careful", "prompt_secondchance",
                     "steer", "oracle", "random"]:
        key = f"{strategy}_correct"
        nc = sum(1 for r in all_results if r.get(key, False))
        print(f"    {strategy:25s}: {nc}/{n} ({nc/n:.1%})")

    unload_model(model)


def generate_careful(model, tok, item, model_key, benchmark, max_tokens):
    """Generate with careful prompting."""
    modified_item = dict(item)
    if benchmark == "gsm8k":
        modified_item["prompt"] = (
            "Think carefully step by step about this problem. "
            "Show your work, then give the final numeric answer after ####.\n\n"
            + modified_item["prompt"]
        )
    elif benchmark == "mmlu":
        modified_item["prompt"] = (
            "Think carefully about this question before answering.\n\n"
            + modified_item["prompt"]
        )
    prompt = format_benchmark_prompt(tok, modified_item, model_key, MODEL_CONFIGS)
    tokens = model.to_tokens(prompt, prepend_bos=True)
    return greedy_generate(model, tokens, max_tokens=max_tokens)


def generate_second_chance(model, tok, item, model_key, draft_answer, max_tokens):
    """Generate with model's draft shown, asking to reconsider."""
    cfg = MODEL_CONFIGS[model_key]
    messages = [
        {"role": "user", "content": item["prompt"]},
        {"role": "assistant", "content": draft_answer[:200]},
        {"role": "user",
         "content": "Wait, please double-check your answer carefully. "
                    "What is the correct answer?"},
    ]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        if cfg.get("native_tools"):
            formatted = tok.apply_chat_template(
                messages, enable_thinking=False, **kwargs,
            )
        else:
            formatted = tok.apply_chat_template(messages, **kwargs)
    except Exception:
        formatted = (f"User: {item['prompt']}\n"
                     f"Assistant: {draft_answer[:200]}\n"
                     f"User: Double-check your answer. What is the correct answer?\n"
                     f"Assistant:")

    bos = getattr(tok, "bos_token", None)
    if bos and formatted.startswith(bos):
        formatted = formatted[len(bos):]

    tokens = model.to_tokens(formatted, prepend_bos=True)
    return greedy_generate(model, tokens, max_tokens=max_tokens)


# ─── Phase 4: Analysis ──────────────────────────────────────────────────────

def run_analysis(model_key, benchmark):
    """Threshold sweep, net benefit, breakdown."""
    results_dir = get_results_dir(model_key, benchmark)

    out_path = os.path.join(results_dir, "analysis.json")
    interventions = load_json(os.path.join(results_dir, "interventions.json"))

    print(f"\n{'='*60}")
    print(f"P4: Analysis — {model_key} on {benchmark}")
    print(f"{'='*60}")

    n = len(interventions)
    p_fail_scores = np.array([r["p_fail"] for r in interventions])
    baseline_correct = np.array([int(r["baseline_correct"]) for r in interventions])

    analysis = {"n": n, "baseline_accuracy": round(float(baseline_correct.mean()), 4)}
    print(f"  {n} test items, baseline accuracy={analysis['baseline_accuracy']:.1%}")

    for strategy in ["prompt_careful", "prompt_secondchance", "steer", "oracle", "random"]:
        key = f"{strategy}_correct"
        intervened_correct = np.array([int(r.get(key, False)) for r in interventions])

        if strategy in ("oracle", "random"):
            acc = intervened_correct.mean()
            net = acc - baseline_correct.mean()
            print(f"  {strategy:25s}: {acc:.1%} (net={net:+.1%})")
            analysis[strategy] = {
                "accuracy": round(float(acc), 4),
                "net_gain": round(float(net), 4),
            }
        else:
            sweep = sweep_thresholds(p_fail_scores, baseline_correct,
                                     intervened_correct, n_thresholds=19)
            best = max(sweep, key=lambda x: x["net_gain"])
            print(f"  {strategy:25s}: best_t={best['threshold']:.2f} "
                  f"acc={best['combined_acc']:.1%} net={best['net_gain']:+.1%} "
                  f"(fires={best['n_fired']}, tp_improved={best['tp_improved']}, "
                  f"fp_degraded={best['fp_degraded']})")
            analysis[strategy] = {
                "threshold_sweep": sweep,
                "best_threshold": best["threshold"],
                "best_net_gain": best["net_gain"],
                "best_combined_acc": best["combined_acc"],
            }

    # Bootstrap CIs
    n_boot = 1000
    for strategy in ["prompt_careful", "prompt_secondchance"]:
        key = f"{strategy}_correct"
        int_correct = np.array([int(r.get(key, False)) for r in interventions])
        boot_gains = []
        for _ in range(n_boot):
            idx = np.random.choice(n, n, replace=True)
            boot_gain = int_correct[idx].mean() - baseline_correct[idx].mean()
            boot_gains.append(boot_gain)
        ci_lo = np.percentile(boot_gains, 2.5)
        ci_hi = np.percentile(boot_gains, 97.5)
        analysis[f"{strategy}_bootstrap_ci"] = [round(float(ci_lo), 4),
                                                 round(float(ci_hi), 4)]
        print(f"  {strategy} 95% CI: [{ci_lo:+.3f}, {ci_hi:+.3f}]")

    # Per-subject breakdown for MMLU
    if benchmark == "mmlu":
        subjects = set(r.get("subject", "") for r in interventions)
        subject_analysis = {}
        for subj in sorted(subjects):
            subj_data = [r for r in interventions if r.get("subject") == subj]
            if not subj_data:
                continue
            bl_acc = np.mean([r["baseline_correct"] for r in subj_data])
            pc_acc = np.mean([r.get("prompt_careful_correct", False) for r in subj_data])
            subject_analysis[subj] = {
                "n": len(subj_data),
                "baseline_acc": round(float(bl_acc), 3),
                "prompt_careful_acc": round(float(pc_acc), 3),
                "net_gain": round(float(pc_acc - bl_acc), 3),
            }
            print(f"    {subj}: bl={bl_acc:.1%} → pc={pc_acc:.1%} (n={len(subj_data)})")
        analysis["per_subject"] = subject_analysis

    save_json(analysis, out_path)
    print(f"\n  Saved: {out_path}")


# ─── Phase 5: Figures ────────────────────────────────────────────────────────

def run_figures(model_key, benchmark):
    """Generate visualizations."""
    results_dir = get_results_dir(model_key, benchmark)
    os.makedirs(FIG_DIR, exist_ok=True)

    analysis = load_json(os.path.join(results_dir, "analysis.json"))
    interventions = load_json(os.path.join(results_dir, "interventions.json"))

    print(f"\n{'='*60}")
    print(f"P5: Figures — {model_key} on {benchmark}")
    print(f"{'='*60}")

    prefix = f"{model_key}_{benchmark}"

    # Fig 1: Threshold sweep
    fig, ax = plt.subplots(figsize=(8, 5))
    for strategy, color in [("prompt_careful", "tab:blue"),
                            ("prompt_secondchance", "tab:green"),
                            ("steer", "tab:orange")]:
        if strategy not in analysis or "threshold_sweep" not in analysis[strategy]:
            continue
        sweep = analysis[strategy]["threshold_sweep"]
        thresholds = [p["threshold"] for p in sweep]
        net_gains = [p["net_gain"] for p in sweep]
        ax.plot(thresholds, net_gains, label=strategy, color=color, linewidth=2)

    ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    ax.set_xlabel("Probe threshold P(fail)")
    ax.set_ylabel("Net accuracy gain")
    ax.set_title(f"Threshold Sweep — {model_key} on {benchmark.upper()}\n"
                 f"(baseline={analysis['baseline_accuracy']:.1%})")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"threshold_{prefix}.png"), dpi=150)
    plt.close()
    print(f"  Saved threshold_{prefix}.png")

    # Fig 2: Bar chart
    fig, ax = plt.subplots(figsize=(10, 5))
    strategies = ["baseline", "prompt_careful", "prompt_secondchance",
                  "steer", "oracle", "random"]
    colors_list = ["gray", "tab:blue", "tab:green", "tab:orange", "tab:purple", "tab:red"]
    n = len(interventions)
    vals = []
    for s in strategies:
        if s == "baseline":
            acc = sum(r["baseline_correct"] for r in interventions) / n
        else:
            acc = sum(r.get(f"{s}_correct", False) for r in interventions) / n
        vals.append(acc)

    x = np.arange(len(vals))
    bars = ax.bar(x, vals, color=colors_list, alpha=0.8)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.1%}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n") for s in strategies], fontsize=9)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Intervention Comparison — {model_key} on {benchmark.upper()}")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"comparison_{prefix}.png"), dpi=150)
    plt.close()
    print(f"  Saved comparison_{prefix}.png")

    # Fig 3: P(fail) scatter
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in interventions:
        p = r["p_fail"]
        bl_correct = r["baseline_correct"]
        pc_correct = r.get("prompt_careful_correct", False)

        if bl_correct and pc_correct:
            color, marker = "tab:green", "o"
        elif not bl_correct and pc_correct:
            color, marker = "tab:blue", "^"
        elif bl_correct and not pc_correct:
            color, marker = "tab:red", "v"
        else:
            color, marker = "gray", "x"
        ax.scatter(p, 1 if bl_correct else 0, c=color, marker=marker,
                   s=30, alpha=0.5, linewidth=0.3)

    ax.axvline(0.5, color="red", linestyle="--", alpha=0.3)
    ax.set_xlabel("P(fail) from probe")
    ax.set_ylabel("Baseline correct")
    ax.set_title(f"Probe Score vs Correctness — {prefix}")
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='tab:green', markersize=8, label='Both correct'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='tab:blue', markersize=8, label='Intervention helped'),
        Line2D([0], [0], marker='v', color='w', markerfacecolor='tab:red', markersize=8, label='Intervention hurt'),
        Line2D([0], [0], marker='x', color='w', markerfacecolor='gray', markersize=8, label='Both wrong'),
    ]
    ax.legend(handles=legend_elements, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"scatter_{prefix}.png"), dpi=150)
    plt.close()
    print(f"  Saved scatter_{prefix}.png")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Step 25: Scaled Intervention Harness")
    parser.add_argument("--model", required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--benchmark", required=True, choices=list(BENCHMARK_CONFIGS.keys()))
    parser.add_argument("--phase", default="all",
                        help="Comma-separated: collect,collect_acts_only,probe_train,intervene,analysis,figures,all")
    args = parser.parse_args()

    phases = args.phase.split(",")
    if "all" in phases:
        phases = ["collect", "probe_train", "intervene", "analysis", "figures"]

    os.makedirs(FIG_DIR, exist_ok=True)

    for k, v in MODEL_CONFIGS[args.model].get("env_vars", {}).items():
        os.environ[k] = v

    for phase in phases:
        if phase == "collect":
            run_collection(args.model, args.benchmark)
        elif phase == "collect_acts_only":
            run_collect_acts_only(args.model, args.benchmark)
        elif phase == "probe_train":
            run_probe_training(args.model, args.benchmark)
        elif phase == "intervene":
            run_interventions(args.model, args.benchmark)
        elif phase == "analysis":
            run_analysis(args.model, args.benchmark)
        elif phase == "figures":
            run_figures(args.model, args.benchmark)
        else:
            print(f"Unknown phase: {phase}")
            sys.exit(1)


if __name__ == "__main__":
    main()
