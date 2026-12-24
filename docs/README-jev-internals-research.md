# What is known about Jev's internals

How is TypeSafe's Jev built and trained, what would its training data look like, and where are
its answers reliable? This note collects published papers, TypeSafe's public GitHub repos, and
black-box evidence from this repo's own wire logs. It complements two other docs:

- [Drone course benchmark testing](README-drone-race-benchmark-testing.md): the API analysis and
  the local judge.
- [Shadow-run comparison](README-shaddow-run-comparison.md): Jev against two llama.cpp models over
  10 seeds.

Researched 2026-12-02. **Scope note:** this note uses no vendor marketing pages or
docs.typesafe.ai pages. Vendor statements appear only where a paper cites them or where they
are in TypeSafe's public GitHub code, and they are marked as such.

## Summary

- **Nothing about Jev's internals has been published.** No architecture, size, base model,
  training data or training algorithm. Two independent papers say so outright: 2611.15592 §1
  and 2609.37647 §4.2.
- **Black-box evidence** points to a language-model backbone that reads option names as text.
  All questions in a request seem to be scored in one pass, and the probabilities are
  post-processed onto a 0.01 grid. `confidence` is computed afterwards from the probabilities,
  with formulas in TypeSafe's own open-source code. All 1,432 answers in our logs match them.
- **Training:** "Reinforcement Learning for Calibrated Decisions" (RLCD) is only a name. Open
  reproductions get good calibration without any RL, using soft cross-entropy plus temperature
  scaling.
- **Reliable** for quick perceptual judgments, where a person could read the answer straight off
  the input. **Unreliable** when the answer has to be derived (math, code, logic), for multi-step
  control, fine-grained labels, and option names with built-in polarity.

## 1. Architecture

### Evidence from this repo

All of this comes from `data/seed_*.json`, the 10-seed shadow study (see
[Method → Shadow mode](README-shaddow-run-comparison.md#shadow-mode)).

- **`confidence` is a fixed function of `probabilities`.**
  [TypeSafe API analysis](README-drone-race-benchmark-testing.md#typesafe-api-analysis) noted
  that `Choice.confidence` (0.82) differs from the top probability (0.85). It matches the
  formula in TypeSafe's open-source
  [`system-one-adapter-python`](https://github.com/typesafe-ai/system-one-adapter-python)
  (`_utils/confidence_metrics.py`):
  - Choice: `(p_max − 1/n) / (1 − 1/n)`. With six options, (0.85 − 1/6)/(5/6) = 0.82.
  - Score: one minus the probability-weighted distance from the most likely level, divided by
    the same quantity for a uniform distribution.

  The match is exact for **716/716 Choice and 716/716 Score answers**. So confidence is not a
  separate output of the model.
- **Probabilities sit on a 0.01 grid.** This was also seen across 2.4 M answers in the
  2609.32160 audit. Jev's distributions are still graded (top-probability median 0.66, see
  [Confidence](README-shaddow-run-comparison.md#confidence)), unlike the all-or-nothing logprobs
  of the local models.
- **Reported `output_tokens` is always 102–103**, whatever the questions (716 responses). It
  looks like a fixed number on the bill rather than generated text.
- **Input tokens were 1,113–1,133 per request**, with three questions sharing one state.

### Evidence from TypeSafe's GitHub org

- **A fork of [LLaDA](https://github.com/typesafe-ai/LLaDA)** ("Large Language Diffusion Models"),
  created July 2025, with no commits of TypeSafe's own. LLaDA is a masked-diffusion language
  model: it reads in both directions and fills in tokens in parallel. That fits a "new
  sampler" story, but a fork with no changes shows interest, not use.
- **A fork of [vLLM](https://github.com/typesafe-ai/vllm)** whose only extra branch adds a
  devcontainer and build notes. It suggests ordinary inference infrastructure and nothing
  more.
- [`WorkflowEvals`](https://github.com/typesafe-ai/WorkflowEvals) scores models by **agreement
  with OpenAI, Anthropic and consensus reference answers**, not ground truth.

### Evidence from independent papers

- **Option names are read as language.** Sun et al. (2609.26758) swapped which definition was
  bound to the names `yes`/`no`, and **32.5%** of Jev's decisions flipped. With `A`/`B` or random
  strings, about 2% flipped. Names with a built-in polarity drive the answer, so the option text
  passes through a language model rather than being treated as fixed class IDs.
- **Questions are answered independently.** Identical repeats change about 1% of decisions
  (≤1.33% in Sun et al.; 4/510 in 2609.32160), which looks like GPU batching noise.
- **"Bidirectional encoder with marker tokens"** appears only in the *Hitchhiker's Guide*
  (2610.33775), attributed to TypeSafe, and was seen only through a summary. Unverified.
- **Open reproductions** (2611.15592 and others; about 70–150 exist) use a small decoder LLM
  (Qwen3 0.6B–27B, LoRA) with a cheap scoring head per option, which scores every option in one
  forward pass. In that study, bidirectional attention *lowered* accuracy, and the size of the
  backbone mattered more than the type of head.

**Best guess (inference):** an LLM-sized backbone with a scoring head per option, all questions
scored in parallel in one pass. The answers are post-processed into rounded distributions,
derived confidences and expected Score values.

## 2. Training

- **RLCD:** the name is all that has been published. No paper, reward or data.
- **Closest public method:** RLCR rewards confidence with a proper scoring rule such as Brier
  score. Its expected reward is highest when the stated confidence equals the actual accuracy
  (cited in 2610.33775). Whether Jev uses it is unknown.
- **Open reproductions** train with soft cross-entropy against "gold" probability distributions,
  then fit temperature scaling on held-out data, with no RL (2611.15592 §3.4–3.5). They reach
  held-out ECE of about 0.06–0.07.
- **Label source (inference):** TypeSafe's own evals treat frontier-LLM answers as the
  reference. That makes it plausible that the training labels are also distilled from frontier
  LLMs or an ensemble of them.

## 3. What a training dataset would look like

This is inference, built on the wire format documented in
[TypeSafe API analysis](README-drone-race-benchmark-testing.md#typesafe-api-analysis). Each
record is one request plus a target distribution for each question:

```json
{"state": {"mission": "...", "aircraft": {...}, "observed": {"path_ahead_m": 3.1, "sectors": {...}}},
 "questions": {
   "maneuver": {"type": "choice", "instructions": "...", "criteria": {"hold_course": "...", "climb": "...", "...": "..."}},
   "risk":     {"type": "score",  "instructions": "...", "criteria": ["clear and open", "...", "..."]},
   "target_truly_lost": {"type": "noul", "instructions": "...", "criteria": {"true": "...", "false": "..."}}},
 "targets": {"maneuver": {"climb": 0.81, "brake": 0.12, "...": 0.07},
             "risk": {"0": 0.05, "1": 0.30, "2": 0.65},
             "target_truly_lost": 0.07}}
```

- **Sources:**
  - Public classification, NLI and QA datasets recast as typed questions. 2611.15592 used 15,
    including BoolQ, MNLI, Banking77, CLINC150 and SQuAD 2.0.
  - Synthetic workflow cases, like TypeSafe's WorkflowEvals collection on Hugging Face.
- **Soft targets:** from disagreement among human annotators, or from votes across several LLMs.
- **Augmentations the published failures call for:**
  - Shuffled option order.
  - Randomized option names, to counter the polarity effect in §1.
  - Pairs of a statement and its negation or complement, constrained to sum to 1. JevBench
    (2611.31533) found complements to be the weakest coherence area for every model it tested.

This repo already produces records of this shape. `fake_typesafe.py --mode shadow` logs the
request and every judge's distribution side by side; see
[Fake TypeSafe server](README-drone-race-benchmark-testing.md#fake-typesafe-server-test-runs-with-no-typesafeai-calls).

## 4. Where Jev is reliable

| Reliable | Unreliable |
|---|---|
| **Sentiment:** IMDB 0.965, SST-2 0.964 | **Fine-grained or noisy labels:** Emotion 0.585, SST-5 0.579 |
| **Language ID:** 0.996 | **Low-resource languages:** AfriXNLI 0.640 |
| **Science multiple choice:** ARC-Challenge 97.7%; MMLU 0.918 (contamination not ruled out) | **Specialized legal text:** AGB-DE F1 0.204 |
| **Judging where the verdict is readable from the text:** RewardBench 92.5 (equal to GPT-6), HaluEval 87.3 | **Verdicts that must be derived:** logic −27.6, math −14.3, code −12.9 points vs GPT-6; JudgeBench 78.6 vs 93.1 |
| **Calibrated Choice probabilities:** pooled ECE 0.028 | **Noul calibration:** multi-label ECE 0.168; thresholds need tuning (UNFAIR-ToS F1 0.50 → 0.75) |
| **High-confidence answers:** 97.8% correct when top p = 1 | **Long prose with no reference answer:** confidence AUROC 0.498, so confident while near chance |
| **Prompt-injection detection:** perfect precision | …but 50% recall |
| | **Multi-step tasks:** ALFWorld 35%, TextWorld 42%, BabyAI 21%; repeats actions that had no effect |
| | **Option names with built-in polarity:** yes/no names flip 32.5% of decisions |
| | **Small gender effects:** +0.05 log-odds favouring women (1.14); 1–3.5% of top answers change on a swap |

Sources: 2609.37647 (37 datasets, jev-1.13.0), 2609.26550 (judging), 2609.26758 (option names),
2610.39747 (gender).

### What the drone course adds

The course questions are quick geometric judgments over a small JSON scene, the kind of task
the table predicts Jev does well:

- Side picks matched the scene's own sector ranges **95%** of the time (162/171). The 30B
  coder's picks matched only 30% of the time. See
  [Does the chosen side match the scene?](README-shaddow-run-comparison.md#does-the-chosen-side-match-the-scene)
- Jev chose `climb` at the full-width low beam **74/74** times. See
  [The low-beam decision](README-shaddow-run-comparison.md#the-low-beam-decision)
- Its risk and target-lost answers are graded rather than all-or-nothing. See
  [Risk and target-lost scores](README-shaddow-run-comparison.md#risk-and-target-lost-scores)

These checks are consistency with the scene's own geometry, not ground truth, on one course.
See [Limitations](README-shaddow-run-comparison.md#limitations).

Where the table says Jev is weak, on multi-step control, the repo already keeps the work in
code. Jev only advises at about 2.5 Hz, and the 50 Hz reflex keeps the veto.

## Caveats

- Every paper here is a 2026 preprint without peer review. Most tested `jev-1.13.0`; this
  repo flew `jev-1.14.0`.
- Some numbers were read from machine summaries of the arXiv HTML pages, not the verbatim text.
  This covers the 2609.26550 tables, the ECE values in 2609.37647 §4.3, and everything from
  2610.33775. Check the originals before quoting them.
- JevBench (2611.31533) tests 21 open models that use Jev's interface. Whether hosted Jev was
  among them is unclear, so its numbers aren't in the table above.

## Sources

Papers:
- Deußer et al., [Evaluating and Benchmarking the System One Model Jev](https://arxiv.org/abs/2609.37647) (2609.37647)
- Rastogi & Saravia, [Small Heads, Strong Decisions](https://arxiv.org/abs/2611.15592) (2611.15592)
- Roitman, [The Hitchhiker's Guide to System 1 Models](https://arxiv.org/abs/2610.33775) (2610.33775)
- Sun et al., [Type-Safe Is Not Error-Free](https://arxiv.org/abs/2609.26758) (2609.26758)
- Feng, [JevBench](https://arxiv.org/abs/2611.31533) (2611.31533)
- Dong et al., [DICE: interface attacks](https://arxiv.org/abs/2610.14404) (2610.14404)
- Tang & Zheng, [Typed Decision Models: An Early Evidence Audit](https://arxiv.org/abs/2609.32160) (2609.32160)
- Li et al., [JEV-as-a-Judge](https://arxiv.org/abs/2609.26550) (2609.26550)
- Havinga, [When the Top Answer Decides: Gender Bias in Decision Models](https://arxiv.org/abs/2610.39747) (2610.39747)
- Ling et al., [Jev in the Wild](https://arxiv.org/abs/2609.30216) (2609.30216)

TypeSafe GitHub repos:
- [system-one-adapter-python](https://github.com/typesafe-ai/system-one-adapter-python)
- [WorkflowEvals](https://github.com/typesafe-ai/WorkflowEvals)
- [LLaDA fork](https://github.com/typesafe-ai/LLaDA)
- [vllm fork](https://github.com/typesafe-ai/vllm)
- [skills](https://github.com/typesafe-ai/skills)
