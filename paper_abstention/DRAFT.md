# Know When You Don't Know: Selective Prediction via Activation Probing in Language Models

## Abstract

We show that a lightweight linear probe trained on a language model's internal activations can predict whether the model will answer a question correctly — *before any tokens are generated*. Rather than attempting to correct failures (which we show provides negligible benefit), we propose **selective prediction**: abstain from answering when the probe predicts failure. On Qwen3-8B, this approach raises effective accuracy from 54.9% to 80.0% on GSM8K (at 55% coverage) and from 21.7% to 88.9% on MMLU (at 15% coverage). At a conservative threshold, the probe achieves 100% precision on GSM8K — every flagged answer was genuinely wrong. We argue this reframes the hallucination problem: you don't need to fix wrong answers if you can reliably detect them.

## 1. Introduction

Large language models hallucinate. They produce confident, fluent, incorrect answers with no external signal that anything is wrong. The dominant research response has been to try to *fix* the outputs — through better prompting, retrieval augmentation, or activation steering. We take a different approach: **just detect the failures and refuse to answer.**

This works because LLMs already "know" when they're about to fail. Prior work has shown that model internals encode truthfulness (Burns et al., 2022; Azaria & Mitchell, 2023; Marks & Tegmark, 2023) and that linear probes on hidden states can predict output correctness (Moreno Cencerrado et al., 2025). However, the dominant framing has been either (a) detecting hallucinations as a research finding, or (b) attempting to intervene on failures. The simple, practical application — **just tell the user you don't know** — has been underexplored.

We make three contributions:

1. **A failure probe that works on both knowledge and reasoning tasks.** Prior work (Moreno Cencerrado et al., 2025) found that correctness probes fail on mathematical reasoning. Our probe achieves 78% accuracy on GSM8K and 88% on MMLU using the same architecture.

2. **A negative result on intervention.** We test four intervention strategies (careful prompting, second-chance prompting, activation steering, oracle) and find negligible or negative effects, establishing that these failures are capability-limited, not effort-limited.

3. **Selective prediction via abstention.** We show that using the probe to abstain rather than intervene produces large accuracy gains on answered questions, with a tunable coverage-accuracy tradeoff.

## 2. Method

### 2.1 Failure Probe

We extract activations from the residual stream of Qwen3-8B (36 layers, d_model=4096) at the final token position after processing the question prompt but before generation. We reduce dimensionality via PCA (50 components) and train a logistic regression probe (C=0.1) to predict binary correctness (pass/fail).

We train one probe per layer and select the best by 5-fold stratified cross-validation accuracy. The probe outputs a scalar p_fail in [0, 1]: the predicted probability that the model will answer incorrectly.

### 2.2 Selective Prediction

Given a threshold t, the system operates as:
- If p_fail >= t: **abstain** (return "I'm not confident in my answer")
- If p_fail < t: **answer** (return the model's generation as usual)

The threshold t controls the tradeoff between coverage (fraction of queries answered) and accuracy (correctness rate on answered queries).

### 2.3 Intervention Baselines

To motivate abstention over correction, we also test four intervention strategies applied when the probe fires:

- **Prompt-careful:** Prepend "Think very carefully, double-check each step" to the prompt
- **Prompt-secondchance:** Show the model its original answer and ask it to verify/redo
- **Activation steering:** Add a "correctness direction" vector to activations at the probe's best layer
- **Oracle:** Apply the careful prompt to every item regardless of probe score (upper bound on prompt-based intervention)

## 3. Experimental Setup

**Model:** Qwen3-8B (greedy decoding, bfloat16)

**Benchmarks:**
- GSM8K (grade school math): 1,319 items, 80/20 train/test split (1,055/264)
- MMLU (multitask knowledge): 300 items across 3 subjects (abstract_algebra, college_physics, high_school_chemistry), 80/20 split (240/60)

**Probe training:** PCA to 50 dimensions, logistic regression with 5-fold stratified CV. No hyperparameter tuning beyond layer selection.

**Hardware:** Single RTX 4090 (24GB). Total compute cost: ~$3.40.

## 4. Results

### 4.1 Probe Quality

| Benchmark | Best Layer | CV Accuracy | Test Accuracy |
|-----------|-----------|-------------|---------------|
| GSM8K     | L20       | 74.3%       | 78.0%         |
| MMLU      | L22       | 85.4%       | 88.3%         |

The probe performs well on both reasoning (GSM8K) and knowledge (MMLU) tasks, contrary to Moreno Cencerrado et al. (2025) who reported failure on math. Optimal layers are in the upper-middle range of the network (L20/36 and L22/36), consistent with prior findings that intermediate layers encode task-relevant features.

### 4.2 Intervention Results (Negative)

| Strategy          | GSM8K Acc | Net Gain | MMLU Acc | Net Gain |
|-------------------|-----------|----------|----------|----------|
| Baseline          | 54.9%     | —        | 21.7%    | —        |
| Prompt-careful    | 55.3%     | +0.4%    | 23.3%    | +1.7%    |
| Prompt-secondchance | 55.3%  | +0.4%    | 25.0%    | +3.3%    |
| Activation steer  | 54.9%    | +0.0%    | 21.7%    | +0.0%    |
| Oracle            | 49.6%     | **-5.3%** | 23.3%   | +1.7%    |
| Random control    | 50.4%     | -4.5%    | 21.7%    | +0.0%    |

**Key finding:** Interventions provide negligible benefit. The oracle result on GSM8K is particularly striking: applying the "careful" prompt to *every* item unconditionally *reduces* accuracy by 5.3 percentage points. This demonstrates that these failures are **capability-limited**: the model cannot solve these problems regardless of prompting strategy. The additional instructions introduce verbosity that disrupts otherwise-correct solutions.

### 4.3 Selective Prediction (Abstention)

#### GSM8K

| Threshold | Abstain | Answer | Precision | Recall | Coverage | Acc (answered) | Lift |
|-----------|---------|--------|-----------|--------|----------|----------------|------|
| 0.20      | 199     | 65     | 56.8%     | 95.0%  | 24.6%    | **90.8%**      | +35.8% |
| 0.50      | 119     | 145    | 75.6%     | 75.6%  | 54.9%    | **80.0%**      | +25.1% |
| 0.80      | 53      | 211    | 86.8%     | 38.7%  | 79.9%    | **65.4%**      | +10.5% |
| 0.95      | 9       | 255    | 100.0%    | 7.6%   | 96.6%    | **56.9%**      | +1.9% |

#### MMLU

| Threshold | Abstain | Answer | Precision | Recall | Coverage | Acc (answered) | Lift |
|-----------|---------|--------|-----------|--------|----------|----------------|------|
| 0.20      | 51      | 9      | 90.2%     | 97.9%  | 15.0%    | **88.9%**      | +67.2% |
| 0.50      | 44      | 16     | 95.5%     | 89.4%  | 26.7%    | **68.8%**      | +47.1% |
| 0.80      | 39      | 21     | 94.9%     | 78.7%  | 35.0%    | **52.4%**      | +30.7% |
| 0.95      | 28      | 32     | 96.4%     | 57.5%  | 53.3%    | **37.5%**      | +15.8% |

**The tradeoff is tunable.** At t=0.5 on GSM8K, the system answers 55% of queries at 80% accuracy — a 25-point lift from 55% baseline. At t=0.95, it answers 97% of queries and achieves 100% precision: the 9 items it refuses to answer are *all wrong*.

On MMLU, the probe is even more discriminative: at t=0.2, it achieves 90.2% precision at 97.9% recall, though the low baseline accuracy (21.7%) means most queries are abstained.

### 4.4 Probe Score Distributions

[See fig_score_distribution.png]

The distributions of p_fail scores for correct vs. incorrect answers show clear separation, particularly on MMLU where wrong answers cluster near p_fail=1.0. On GSM8K the separation is noisier but still actionable.

## 5. Discussion

### Why abstention, not correction?

Our intervention experiments show that once the model has committed to a wrong reasoning path, prompt-level interventions cannot rescue it. The oracle baseline — where we *always* apply the careful prompt regardless of probe score — actually degrades GSM8K performance. This means the failures detected by the probe are not due to insufficient attention or effort; the model genuinely lacks the capability to solve these specific problems.

This makes abstention the natural response. A system that says "I don't know" when it can't help is far more useful than one that confidently provides wrong answers.

### The hallucination framing

Hallucination is typically framed as a generation problem requiring a generation solution. We argue it is better framed as a **trust calibration** problem. Users don't need every answer to be correct — they need to know *which* answers to trust. A probe that flags unreliable responses at 75-95% precision solves the practical problem even if the underlying capability gap remains.

### Limitations

- **Single model:** We test only Qwen3-8B. Generalization to other architectures and scales is unknown.
- **MMLU sample size:** Our MMLU test set is small (n=60). The high accuracy may not hold at scale.
- **Static threshold:** A fixed threshold doesn't account for task-specific difficulty distributions. Adaptive thresholds could improve coverage.
- **Compute cost of probing:** Extracting activations requires a forward pass. For models already running inference, this adds minimal overhead, but it does require access to internals (incompatible with API-only access).

## 6. Related Work

**Correctness probing:** Moreno Cencerrado et al. (2025) train linear probes on pre-generation activations to predict correctness, finding success on knowledge tasks but failure on math reasoning. We extend this to show math probing is viable. Zhang et al. (2025) probe reasoning model hidden states during chain-of-thought for early exit.

**Truthfulness detection:** Burns et al. (2022) find unsupervised truth directions via CCS. Azaria & Mitchell (2023) classify truth/falsehood from hidden layers at 71-83%. Marks & Tegmark (2023) identify linear truth structure in activations.

**Hallucination detection:** Ji et al. (2024) achieve 84% hallucination detection from internal states across 700+ datasets. Slobodkin et al. (2023) show unanswerable questions are linearly separable in activation space. Chuang et al. (2024) detect hallucinations from attention patterns alone.

**Activation intervention:** Li et al. (2023, ITI) steer activations toward truthfulness on TruthfulQA. Zou et al. (2023, RepE) read and control high-level concepts via representation engineering. Our negative intervention results complement this literature.

**Selective prediction:** The selective prediction / "learning to reject" framework is well-studied in classical ML (Chow, 1957; El-Yaniv & Wiener, 2010) but underexplored for LLMs with activation-based confidence. Most LLM abstention work uses output-level signals (logit entropy, verbalized confidence).

## 7. Conclusion

The hallucination problem has a simpler solution than commonly assumed: detect failures from internal activations and abstain. A lightweight linear probe trained on a few hundred examples can flag incorrect answers with 75-95% precision, enabling a tunable tradeoff between coverage and reliability. Rather than building increasingly complex correction mechanisms, we can build systems that honestly communicate their uncertainty — using signals the model already computes.

## Figures

1. `fig_coverage_vs_accuracy.png` — Coverage vs accuracy-when-answering tradeoff
2. `fig_precision_recall.png` — Precision-recall curves for failure detection
3. `fig_score_distribution.png` — Probe score distributions for correct vs wrong answers
4. `fig_layer_accuracy.png` — Probe accuracy by layer across benchmarks

## Reproducibility

All experiments run on a single RTX 4090 for ~$3.40 total compute. Code: `compute_abstention.py`, `make_figures.py`. Raw data in `data/`.
