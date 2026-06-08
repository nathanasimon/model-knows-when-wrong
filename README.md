# The model knows when it's wrong — and you can read it for ~1× inference

A frozen LLM's residual stream already encodes whether its own answer is about to be wrong. A
single **linear probe** on those activations recovers that signal cheaply, and you can act on it
two ways: **abstain** (selective prediction) or **self-correct** (probe-gated re-prompting). Both
beat the obvious baselines, and both cost roughly one extra matrix multiply.

This repo collects two linked results plus a serving harness.

## 1. Selective prediction via activation probing — `paper_abstention/`

[`paper_abstention/DRAFT.md`](paper_abstention/DRAFT.md) — *"Know When You Don't Know."* A linear
probe on Qwen3-8B residual activations predicts answer correctness well enough to drive an
abstention rule: refuse to answer when the probe is unconfident, and accuracy-on-attempted climbs
along a clean coverage–accuracy curve. The signal peaks in the middle layers (~20–22 of 36).

- Probe correctness accuracy: **~88% MMLU, ~78% GSM8K**.
- Result JSONs in [`paper_abstention/data/`](paper_abstention/data/); figures alongside.

## 2. Probe-guided correction — `probe-guided-correction/`

[`probe-guided-correction/README.md`](probe-guided-correction/README.md) — the "free lunch."
When the probe fires (predicts the answer is wrong), append *"Wait — please double-check your answer
carefully."*; otherwise keep the original answer. The probe makes the intervention **selective**,
which is the whole point: always-double-check hurts, because it makes the model second-guess answers
that were already correct.

- MMLU: 21.7% → **25.0%** (+3.3 pp, no false-positive degradation).
- GSM8K: 54.9% → 55.3% (within noise — honest null on the harder set).
- Cost: ~1.14× baseline inference (read one existing activation + one matmul).
- Activation *steering* (adding a mean-difference direction) had **zero** effect — only the
  re-prompting intervention worked. Documented, not hidden.

## 3. Live confidence monitor — `serve_with_probe.py`

An OpenAI-compatible server that runs the failure probe inline and exposes the per-response
confidence signal, so a coding/agent harness can flag low-confidence steps invisibly.
Design notes in [`notes/STEP27_PROBE_MONITOR.md`](notes/STEP27_PROBE_MONITOR.md).

## Contents

```
paper_abstention/         # selective-prediction paper draft, code, figures, result JSONs
probe-guided-correction/  # the +3.3pp MMLU self-correction experiment
serve_with_probe.py       # OpenAI-compatible server with an inline confidence probe
failure_probe_intervention.ipynb   # exploratory notebook
notes/                    # results-and-future + probe-monitor design
```

## Where this sits in the larger story

Part of a five-repo line of work on reading decisions out of frozen models with **linear probes**.
The companion **probe-method-comparison** repo shows why linear (not SAE) is the probe that
generalizes; **cc++-linear-safety-probe** applies the same idea to safety classification.

## Caveats

- Qwen3-8B only; the +3.3 pp MMLU gain is modest and the GSM8K result is a null.
- The probe is trained and evaluated on the same task distribution — transfer is untested here
  (and the routing experiment in probe-method-comparison shows thresholds don't always transfer).

## License

MIT — see [LICENSE](LICENSE). Original research by Nathan Simon.
