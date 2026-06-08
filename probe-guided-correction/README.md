# Your Model Already Knows When It's Wrong

Using interpretability to improve LLM accuracy at inference time — no fine-tuning required.

A linear probe trained on residual stream activations predicts whether a model will answer correctly. When it detects a likely error, a simple re-prompt recovers the correct answer. On MMLU: **+3.3 pp accuracy with zero degradation on correct answers.**

![Initial results](figures/initial_results.png)

## The observation: failure is encoded in activations

A linear classifier on a single layer's residual stream can predict whether the model will answer a question correctly — 88% accuracy on MMLU, 78% on GSM8K. The signal peaks around layers 20–22 (of 36).

![Probe accuracy by layer](figures/probe_by_layer.png)

## The intervention: selective re-prompting

When the probe fires, we append *"Wait — please double-check your answer carefully."* When it doesn't fire, we keep the original answer. This is not the same as always asking the model to double-check (which often hurts by second-guessing correct answers). The probe makes it *selective*.

![Correction example](figures/blog_correction_example.png)

## The result: a free lunch on MMLU

The probe-guided intervention improves accuracy at *every* threshold tested, with zero false-positive degradation — the intervention never flipped a correct answer to incorrect.

![Free lunch](figures/free_lunch.png)

## The cheapest possible verifier

The probe reads a vector that already exists during the forward pass. Scoring is a single matrix multiply. Total overhead at the optimal threshold: ~1.14x baseline inference cost.

![Cost comparison](figures/cost_benefit.png)

## Results

| | GSM8K (n=264) | MMLU (n=60) |
|---|---|---|
| Baseline | 54.9% | 21.7% |
| + second-chance prompt | **55.3%** (+0.4 pp) | **25.0%** (+3.3 pp) |
| + careful prompt | 55.3% (+0.4 pp) | 23.3% (+1.7 pp) |
| + activation steering | 54.9% (+0.0 pp) | 21.7% (+0.0 pp) |
| Probe accuracy | 78% | 88% |

## What didn't work

**Activation steering** — adding a mean-difference direction vector to the residual stream had zero effect. The probe can *read* the failure signal, but the mean direction doesn't capture the causal structure needed to *fix* it.

## Limitations

- MMLU results on 60 test items (3 subjects). Needs replication at larger n.
- Only tested on Qwen3-8B.
- The "double-check your answer" intervention is blunt — domain-specific prompts could do better.

## Reproduce

```bash
pip install torch transformer-lens datasets scikit-learn matplotlib
python step25_scaled_intervention.py --model qwen3_8b --benchmark mmlu --phase all
```

Model: [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B). Hardware: RTX 4090. Total compute cost: ~$5 on [Vast.ai](https://vast.ai).
