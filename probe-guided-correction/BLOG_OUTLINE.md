# Your Model Already Knows When It's Wrong

## Hook

When an LLM is about to give a wrong answer, the information is already there — encoded in its activations, layers before the final token is generated. We trained a linear probe to read this signal, then used it to trigger a self-correction prompt. On MMLU, this recovered +3.3 percentage points of accuracy with zero degradation on questions the model already got right.

The entire detection mechanism is a logistic regression that trains in under a second. The intervention is a single follow-up prompt. No fine-tuning, no extra parameters, no architectural changes.

---

## 1. The observation: failure is predictable from activations

> *Figure: probe_by_layer.png*

Start with the surprising finding. Take Qwen3-8B, run it on MMLU and GSM8K, and extract residual stream activations at the last token position before generation starts. Train a linear classifier to predict: will this answer be correct?

It works. A single-layer linear probe achieves 88% accuracy on MMLU and 78% on GSM8K. The model "knows" it's going to fail — the information is linearly accessible in intermediate layers, peaking around layers 20–22 of 36.

This isn't entirely new — prior work on representation engineering and probing has shown models encode confidence-like signals. What's new is using this signal to actually *do something about it* at inference time.

## 2. The intervention: selective re-prompting

> *Figure: blog_correction_example.png (already built)*

The idea is simple:
1. Run the model on a question
2. Before accepting the answer, score P(error) from the activations
3. If P(error) > threshold, append: "Wait — please double-check your answer carefully."
4. If P(error) < threshold, keep the original answer unchanged

This is not the same as always asking the model to double-check (which often hurts — it second-guesses correct answers). The probe makes it *selective*.

## 3. The result: a free lunch on MMLU

> *Figure: initial_results.png (already built)*

On MMLU:
- Baseline: 21.7%
- With probe-guided second chance: 25.0% (+3.3 pp)
- False-positive degradation: **zero** — across all 19 thresholds tested, the intervention never flipped a correct answer to incorrect

This is the key finding. The probe is selective enough that intervention only fires on items the model is genuinely struggling with. When it fires on a correct answer by mistake, the model's second attempt is still correct.

On GSM8K the effect is smaller (+0.4 pp), likely because math errors are more fundamental — wrong reasoning chains that a simple "try again" can't fix.

## 4. Why this matters: interpretability as an inference-time tool

> *Figure: cost_benefit.png (new — shows the compute tradeoff)*

Most interpretability work is about understanding models. This is about *using* interpretability to make models better at runtime.

The probe adds ~0.01% compute overhead (one matrix multiply). The re-generation when the probe fires adds ~14% overhead at optimal threshold. Total cost: ~1.14x baseline inference, for a meaningful accuracy gain.

Compare this to:
- Fine-tuning: expensive, changes the model, needs curated data
- Ensembling: 2–5x compute for comparable gains
- Longer chain-of-thought: higher latency, more tokens, not always effective
- Best-of-N sampling: N× compute, needs a verifier anyway

A linear probe is the cheapest possible verifier. And because it reads from the model's own internal state rather than its text output, it has access to signal the model "chose" not to express.

## 5. What didn't work: activation steering

We also tried a more direct intervention: instead of re-prompting, add a steering vector to the residual stream — the mean difference between "correct" and "incorrect" activations. Push the model's internals toward the "correct" direction.

This had zero effect on both benchmarks. The probe can *read* the failure signal, but the mean direction doesn't capture the causal structure needed to *fix* it. This is consistent with recent findings that linear probes can detect features that aren't causally mediating the output.

## 6. Limitations and next steps

- **Sample size.** MMLU results are on 60 test items (3 subjects). Needs replication across more subjects and larger n.
- **Intervention is blunt.** "Double-check your answer" is the simplest possible prompt. Domain-specific interventions (e.g., "recheck your arithmetic" for math) could be more effective.
- **Only tested on one model.** Qwen3-8B. The probe architecture should transfer but the optimal layer and threshold won't.
- **Steering.** Mean-difference directions are too crude. Sparse probing or causal mediation analysis might find better intervention targets.

## 7. Try it yourself

Link to repo. The entire pipeline — collection, probe training, intervention, analysis — runs in a single script. Collection and intervention need a GPU (~$5 total on Vast.ai). Everything else is CPU.

---

## Figures needed

1. **probe_by_layer.png** — Probe accuracy vs. layer number for both benchmarks. Shows the information emerging in middle layers. *(new)*
2. **blog_correction_example.png** — Single worked example of detection + correction. *(done)*
3. **initial_results.png** — Bar charts of probe accuracy and intervention gains. *(done)*
4. **cost_benefit.png** — The "free lunch" visualization: accuracy gain vs. compute overhead, comparing probe to alternatives. *(new)*
