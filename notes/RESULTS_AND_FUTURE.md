# Circuit Tracing Research: Results & Future Experiments

## Project Overview

This project investigates how small language models (1-2B parameters) internally represent knowledge, make decisions, and fail. We use circuit tracing, linear probes, and causal interventions across three models: Llama-3.2-1B, Gemma-3-1B, and Qwen3-1.7B.

---

## Part 1: Domain Knowledge Circuits (Steps 19–21)

**Question:** Is domain knowledge (math, physics, biology, chemistry, CS, history) localized in specific model regions, or distributed?

### Result: Distributed, with exceptions

Layer entropy across all models and domains ranges 0.92–0.99 (1.0 = perfectly uniform). No model has a localized "physics module" or "biology module." Domain-selective features (≥30% of domain, <15% of control) spread across nearly all layers.

| Model | Math | Physics | Biology | Chemistry | CS | History |
|-------|------|---------|---------|-----------|-----|---------|
| Llama-1B | 583 feats | 439 | 341 | 451 | 830 | 814 |
| Gemma-1B | 1219 | 999 | 918 | 816 | 959 | 1154 |
| Qwen3-1.7B | 190 | 149 | 166 | 196 | 428 | 432 |

**Exception: Chemistry.** Highest single-feature causal effect across all domains: ΔP=0.17 (Llama), ΔP=0.15 (Gemma), ΔP=0.12 (Qwen3). Formulaic/symbolic knowledge (chemical formulas, symbols) may be more concentrated than conceptual knowledge.

**Cross-domain sharing** is low but non-zero. Biology↔Chemistry share the most features (Jaccard=0.16 on Gemma), consistent with their conceptual overlap. Math↔History share almost nothing.

---

## Part 2: Tool-Use Routing (Steps 12–18)

**Question:** When a model decides to call a calculator vs answer directly, is that decision localized?

### Result: Massively distributed

Single-feature interventions change P(route) by <0.003 across all models. Tool-use routing is not controlled by a small set of "routing features" — it's a whole-network computation.

**But detection is easy.** Linear probes achieve perfect in-distribution accuracy (AUC=1.0) for detecting routing decisions from residual stream activations. The signal is there, it's just spread across many features.

**OOD generalization is the hard part.** When tested on out-of-distribution prompts:

| Method | ID AUC | OOD AUC | OOD g-mean² |
|--------|--------|---------|-------------|
| Linear probe | 1.000 | 0.903 | 0.150 |
| Attention probe | 1.000 | 0.895 | 0.150 |
| SAE probe | 1.000 | 0.330 | 0.101 |
| Few-shot LLM + confidence | 1.000 | **0.904** | **0.701** |

LLM-based monitors beat white-box probes OOD because they reason about *semantics* (question difficulty) rather than memorizing surface features.

---

## Part 3: Math Skill Decomposition (Steps 22–23)

**Question:** When a model "does math," at least 5 distinct cognitive operations are involved. Do they share circuits or use distinct ones?

### Conditions tested (20 stimuli each, 140 total):

| Code | Operation | Example |
|------|-----------|---------|
| A | Recall | "What is the formula for area of a circle?" → "π" |
| B | Compute (easy) | "What is 7 times 8?" → "56" |
| C | Compute (hard) | "What is 47 times 13?" → "611" |
| D | Tool-route | [calculator available] "What is 47 times 13?" → `<tool_call>` |
| E | Tool-relay | [tool returned 611] → "The answer is 611" |
| F | Explain | "Explain how to compute 47 times 13" → "To multiply..." |
| G | Control | "What color is the sky?" → "Blue" |

### Results: Three clusters of operations

**Cluster 1: Math knowledge (A, B, C) — high mutual overlap**

| Pair | Qwen3 Jaccard | Llama Jaccard | Interpretation |
|------|---------------|---------------|----------------|
| A↔B (Recall vs Easy) | **0.674** | **0.496** | Knowing and doing share circuits |
| B↔C (Easy vs Hard) | **0.583** | **0.577** | Same algorithm, scales with difficulty |
| A↔C (Recall vs Hard) | **0.551** | **0.428** | Even recall and hard compute overlap |

Probe accuracy for A vs B is only 0.75 — the model uses mostly the same representations for recalling "7×8=56" and computing "7×8." This means you can't selectively remove math computation without also losing math recall.

**Cluster 2: Tool operations (D, E) — moderate mutual overlap, low math overlap**

| Pair | Qwen3 Jaccard | Llama Jaccard |
|------|---------------|---------------|
| D↔E (Route vs Relay) | 0.189 | 0.279 |
| C↔D (Compute vs Route) | **0.110** | **0.052** |
| C↔E (Compute vs Relay) | 0.161 | 0.058 |

Tool-routing (D) peaks at layer 19 (Qwen3) vs math at layer 5. These are spatially separated in the network. Tool-use is a **domain-agnostic meta-skill**, not a math-specific operation.

**Cluster 3: Explanation (F) — distinct from both**

| Pair | Qwen3 Jaccard | Llama Jaccard |
|------|---------------|---------------|
| C↔F (Compute vs Explain) | 0.154 | 0.069 |

Explaining math does NOT activate the same circuits as doing math. It peaks at layer 18 (same as tool operations), suggesting explanation is more of an instruction-following/formatting task than a computational one.

**Baseline: Math vs Non-math = 0.000 Jaccard.** Complete separation. The experiment's controls work.

### Layer geography

| Condition | Peak Layer (Qwen3) | Peak Layer (Llama) |
|-----------|--------------------|--------------------|
| A (Recall) | 5 | 7 |
| B (Easy compute) | 5 | 5 |
| C (Hard compute) | 5 | 5 |
| D (Tool-route) | 19 | 8 |
| E (Tool-relay) | 18 | 8 |
| F (Explain) | 18 | 0 |

Math knowledge lives in early-middle layers. Tool/format decisions happen in later layers.

---

## Part 4: Failure Detection (Step 22b)

**Question:** Can we detect from a model's activations whether it's about to get a math problem wrong?

### Result: Yes, but weakly

| Model | Best Accuracy | Chance | Signal |
|-------|--------------|--------|--------|
| Qwen3 (pooled A+B+C) | **0.82** | 0.62 | +0.20 above chance |
| Llama (pooled A+B+C) | **0.82** | 0.53 | +0.29 above chance |
| Qwen3 Recall only | 0.80 | 0.55 | +0.25 |
| Qwen3 Easy compute | **0.90** | 0.70 | +0.20 |
| Llama Recall only | **0.85** | 0.60 | +0.25 |

### Comparison to sycophancy detection (Step 14)

| Detection task | ID Accuracy | Signal clarity |
|----------------|-------------|----------------|
| Sycophancy/routing (Step 14) | **1.00** | Crystal clear |
| Failure prediction (Step 22b) | **0.82** | Detectable but noisy |

The model "knows" when it's uncertain — but not always. The 18% where the probe fails are cases where the model is confidently wrong with no detectable internal difference from being confidently right. These are the dangerous hallucinations.

---

## Key Findings Summary

1. **Domain knowledge is distributed** (entropy 0.92–0.99), but formulaic knowledge (chemistry) is slightly more concentrated.

2. **Knowing and doing share circuits** (Jaccard 0.50–0.67). You cannot remove math computation without also removing math recall.

3. **Tool-use is a separate meta-skill** (Jaccard 0.05–0.11 with math). It lives in later layers and uses mostly distinct features. This means tool-use training should transfer across domains.

4. **Explaining ≠ computing** (Jaccard 0.07–0.15). Explanation is an instruction-following task, not a reactivation of compute circuits.

5. **Models partially know when they'll fail** (0.82 accuracy), but the signal is much weaker than routing decisions (1.0 accuracy). The hard cases — confident wrong answers — remain undetectable.

6. **OOD generalization is the critical bottleneck.** Probes that work perfectly in-distribution collapse out-of-distribution. LLM-based monitors generalize better than linear probes.

---

## Future Experiments

### Experiment A: Cross-Domain Failure Generalization

**Question:** Does a "going to fail" probe trained on math transfer to physics, biology, or history?

**Why it matters:** If the failure signal is domain-general (a universal "I'm uncertain" direction), it could become a practical hallucination detector. If it's domain-specific, we need per-domain probes.

**Method:** We already have residual stream activations from step 20 (6 domains × 20 stimuli × 3 models) and validation data. Train a failure probe on math, test on other domains. ~10 minutes to run with existing data.

**Expected outcome:** Partial transfer. The failure signal likely has a domain-general component (uncertainty magnitude) and a domain-specific component (what kind of uncertainty).

### Experiment B: Confidence Calibration vs Probe Detection

**Question:** Does the failure probe beat simple output entropy (softmax confidence)?

**Why it matters:** If a linear probe on hidden states doesn't beat just looking at how confident the model's output distribution is, the probe isn't adding value. If it does beat softmax entropy, it means there's internal information about correctness that the model doesn't surface in its output.

**Method:** Compare three detectors on the same test set: (1) our residual stream probe, (2) softmax entropy at the output layer, (3) logit lens entropy at intermediate layers. Score by AUROC for predicting correct/incorrect.

### Experiment C: Scaling the Failure Signal

**Question:** Does the failure detection signal get stronger or weaker in larger models?

**Why it matters:** If larger models are better calibrated internally (stronger failure signal), interpretability-based hallucination detection becomes more viable at production scale. If the signal stays weak, we need different approaches.

**Method:** Run the same failure analysis on Qwen3-4B or Llama-3.2-3B (if VRAM allows with quantization). Compare probe accuracy to the 1.7B/1B results.

### Experiment D: Confident-Wrong Feature Analysis

**Question:** What's different about the ~18% of failures where the model is confidently wrong?

**Why it matters:** These are the most dangerous hallucinations — the model produces a wrong answer with high confidence and no detectable internal uncertainty signal. Understanding what makes these different could reveal architectural weaknesses.

**Method:** Isolate the confidently-wrong cases (high P(wrong answer), probe predicts "will succeed"). Compare their circuit traces to confidently-right cases. Look for missing or aberrant features. This is a small-N analysis (probably ~5-10 cases) so it would be qualitative.

### Experiment E: Intervention-Based Failure Prevention

**Question:** Can we causally induce or prevent failures by intervening on the failure-predictive features?

**Why it matters:** If we find features whose activation correlates with failure, and zeroing those features improves accuracy, we have a mechanism for steering models away from errors at inference time.

**Method:** Identify the top features from the failure probe direction. Zero/amplify them during inference. Measure whether accuracy on the hard math problems (condition C) changes. This is a direct test of whether the "uncertainty signal" is causal or merely correlational.

### Experiment F: Tool-Use Transfer Across Domains

**Question:** Do tool-routing circuits trained on math also activate for non-math tool use?

**Why it matters:** Step 22 showed tool-routing is distinct from math computation (Jaccard 0.05–0.11). If the same routing features activate for code execution tools, search tools, or other API calls, tool-use is truly a general-purpose meta-skill that trains once and transfers everywhere.

**Method:** Design stimuli for non-math tool scenarios (web search, code execution, file operations) using the same Qwen3-1.7B model. Run circuit tracing and compare feature overlap with condition D from step 22.

### Experiment G: Real-Time Hallucination Detection System

**Question:** Can we build a practical system that flags likely hallucinations before they reach the user?

**Why it matters:** This is the applied endpoint of the entire research line. Even imperfect detection (0.82 accuracy) is useful if it triggers a "low confidence" warning or forces tool-use.

**Method:** Combine the failure probe (internal signal) with softmax entropy (output signal) and a lightweight LLM monitor (semantic signal). Evaluate the ensemble on a diverse benchmark (TruthfulQA, HaluEval, or similar). The step 14 results suggest ensembling white-box and LLM monitors outperforms either alone.

---

## Priority Ranking

| Priority | Experiment | Effort | Expected Impact |
|----------|-----------|--------|-----------------|
| 1 | A: Cross-domain failure transfer | Low (existing data) | Determines if hallucination detection is viable |
| 2 | B: Probe vs confidence | Low (existing data) | Validates the approach adds value |
| 3 | D: Confident-wrong analysis | Medium | Identifies most dangerous failure mode |
| 4 | E: Intervention-based prevention | Medium | Causal test of steering |
| 5 | C: Scaling the signal | Medium-High | Production relevance |
| 6 | F: Tool-use transfer | Medium | Architectural insight |
| 7 | G: Real-time system | High | Applied endpoint |

Experiments A and B can be done with data already on disk. They should come first because they determine whether the entire research direction is worth pursuing at scale.
