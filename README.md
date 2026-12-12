# Verifiable Data Curation and Empirical Mixture Optimization for Multi-task SFT

This project post-trains **Qwen3.5-9B-Base** with LoRA supervised fine-tuning, so that a single model handles
instruction following, math reasoning and Python code generation. It is organized around two questions:

1. **Data-centric post-training.** Synthetic instruction-following data often fails the very constraints it is
   supposed to demonstrate. Can we use *verifiable constraints* to measure that, and does filtering on it make
   instruction tuning better?
2. **Empirical SFT optimization.** With three domains competing for one training budget, how much does the data
   mixture matter, which hyperparameters matter, and how much of an observed difference is just seed noise?

**Highlights**

- A rule-based audit of 29,962 constraint-bearing instruction examples. It verifies each response against the
  constraints extracted from its prompt, without an LLM judge. Training on the strict, verified subset improved IFEval
  by **+4.3 points** (73.8 vs 69.5) over a relaxed subset of the same size.
- A 2^(3−1) fractional-factorial study of the data mixture, a one-factor-at-a-time hyperparameter sweep, a seed replicate
  and an exact rerun: **10 full-benchmark runs** in total. All effects are reported against the seed difference.
- The selected configuration took the base model from 47.5 / 17.0 / 63.8 to **79.9 / 59.8 / 77.0**
  (IFEval / MATH-500 / MBPP).

---

## 1. Data-centric post-training: filtering with verifiable constraints

### Motivation

The Persona IF subset of the Tülu-3 SFT mixture contains about 30K prompts with explicit, machine-checkable
constraints ("exactly 150 words", "include the keyword *sail* twice", "wrap the answer in JSON"). The responses are
model-generated, so some of them violate their own constraint. Fine-tuning on those examples rewards the opposite of
the target behavior. Most IF data pipelines filter on generic quality signals. This one asks a narrower, checkable
question: *does the response satisfy the constraints its prompt states?*

### Method

```mermaid
flowchart LR
    A[Prompt] --> B[Regex constraint<br/>extraction + scope]
    B --> C{Rule available?}
    C -- no --> U1[UNKNOWN: no rule]
    C -- scope unclear --> U2[UNKNOWN: scoped]
    C -- yes --> D[IFBench verifier<br/>+ independent count]
    D -- all pass --> P[PASS]
    D -- any fail --> F[flagged]
    D -- checks disagree --> R[review_needed]
```

- **Extraction.** Regular expressions pull out counts (words, paragraphs, bullets, capitalized words), keywords,
  formats (JSON, endings, case) and comparison operators ("exactly", "at most", "at least"). The extractor also records
  scope: a constraint on "each paragraph" is not checked as if it applied to the whole response. Ambiguous wording
  ("for example", "approximately", "either ... or") leaves the constraint unchecked.
- **Verification.** Each extracted constraint is checked with the rule-based verifiers from
  [IFBench](https://github.com/allenai/IFBench), cross-checked by an independent Python counter. Only the verifier code
  is reused, never IFBench's evaluation prompts.
- **Development protocol.** Rules were iterated on a 200-example development set and then checked on a disjoint
  200-example holdout, so that the rule set is not tuned to the examples it reports on.
- **Why not an LLM judge.** A pilot with a local 8B judge (Qwen3-8B, 40 examples) left 38 of 40 unresolved: the judge
  invented constraints that were not in the prompt and truncated long verdicts. Deterministic checks are narrower
  but auditable, which is the property a data filter needs most.

### Audit results (n = 29,962)

| Status | Definition | Count | Share |
|---|---|---:|---:|
| PASS | every extracted and checked constraint holds | 3,577 | 11.9% |
| flagged | at least one checked constraint fails | 943 | 3.1% |
| review_needed | checks inconclusive or in disagreement | 1,700 | 5.7% |
| UNKNOWN, no rule | no supported constraint found | 22,448 | 74.9% |
| UNKNOWN, scoped | constraint scope not reliably determined | 1,294 | 4.3% |

PASS means the *checked* constraints hold, not that the response is fully compliant. UNKNOWN means the response is
unverified, not that it is bad. Verifier coverage is the main limitation: about three quarters of prompts contain no
constraint the rules can check.

### Selection policy

1. Remove all flagged and review_needed examples, plus structurally invalid human-written rows (36,024 remain).
2. Mix human-written No Robots and Persona IF **50 : 50**, to keep the general instruction diversity of human data.
3. Within Persona IF, sample **PASS : UNKNOWN = 70 : 30**. This enriches verified examples while keeping constraint
   types the rules cannot check yet; dropping all UNKNOWN examples would bias the data toward easy-to-check formats.
4. The PASS pool is the binding constraint: 3,577 / 0.7 = 5,110 Persona IF rows, so **10,220** examples in total
   (5,110 No Robots, 3,577 PASS, 1,533 UNKNOWN).
5. Screen every prompt against the evaluation benchmarks (NFKC-normalized substring match): 0 overlaps.

### Does it help? A controlled A/B test

Two 2,000-example training sets share the same 1,000 No Robots rows and differ only in their Persona IF half:

| | Strict | Relaxed |
|---|---|---|
| PASS share within Persona IF | 70% | 12% |
| flagged / review_needed rows | all removed | 31 / 61 kept (only 74 high-confidence violation candidates removed) |
| **IFEval after instruction SFT** | **73.8** | 69.5 |

The strict policy wins by 4.3 points. Two caveats: the comparison is single-seed, and it changes two factors at once
(exclusion of flagged and review_needed rows, and PASS enrichment). It supports the policy as a whole, not either
ingredient alone. The natural next experiment is a 2×2 that separates them, run over several seeds.

---

## 2. Empirical SFT optimization

### Questions and design

Three domain pools compete for one training budget: instruction (10.2K curated rows), math (GSM8K, 7.4K) and code
(a 20K subset of a 424K-row pool). Following Dong et al. (ACL 2024), who find that each ability depends on the
*absolute amount* of its domain data (general instruction ability saturating early, math and code continuing to scale), the
factors are **absolute counts, not ratios**.

| Stage | Purpose | Runs |
|---|---|---|
| 2^(3−1) fractional factorial | main effects of instruction count (3K / 10.2K), GSM8K repetition (×1 / ×2), code count (10K / 18K) | R1–R4 |
| One factor at a time around the best run | learning rate (1e-4 / 4e-4 / 6e-4) and training length (2 epochs) | T1–T4 |
| Seed replicate | how much changes when only the random seed changes (LoRA init, data order, and which rows are sampled from each pool) | T0 |
| Exact rerun | same seed and same examples; isolates training nondeterminism | R1-repro |

The half-fraction uses defining relation I·M·C = +1. Each main effect is therefore aliased with the two-factor
interaction of the other two factors. That is the price of estimating three effects in four runs, and it limits the
conclusions accordingly.

Fixed settings: LoRA rank 32, batch 32, Adam (β = 0.9, 0.95), learning rate 2e-4 with linear decay to 10%, one epoch,
loss on assistant tokens only, 4,096-token limit. Evaluation: full IFEval, MATH-500 and MBPP (sanitized) with greedy
decoding.

### Results

![SFT sweep](docs/sft_sweep.png)

| Run | Instruction / GSM8K / Code | Change | IFEval | MATH-500 | MBPP | Avg |
|---|---|---|---:|---:|---:|---:|
| **R1** | 3K / ×1 / 18K | | **79.89** | 59.80 | 77.04 | **72.24** |
| R2 | 10.2K / ×1 / 10K | | 75.13 | 58.00 | 76.26 | 69.80 |
| R3 | 3K / ×2 / 10K | | 76.38 | 58.40 | 76.65 | 70.48 |
| R4 | 10.2K / ×2 / 18K | | 77.01 | 57.80 | 77.43 | 70.75 |
| T0 | as R1 | seed 7 | 77.24 | 59.20 | 77.43 | 71.29 |
| T1 | as R1 | lr 1e-4 | 77.62 | **60.00** | 75.88 | 71.16 |
| T2 | as R1 | lr 4e-4 | 76.50 | 59.40 | **77.82** | 71.24 |
| T3 | as R1 | lr 6e-4 | 74.17 | 55.80 | 75.10 | 68.36 |
| T4 | as R1 | 2 epochs | 79.70 | 58.00 | 75.10 | 70.93 |
| R1-repro | as R1 | exact rerun | 79.62 | 59.00 | 76.65 | 71.76 |

Base model: 47.5 / 17.0 / 63.8. All numbers are recomputed from `results/*_eval_full.json`. (In `T4_ep2_run.json`, written by an earlier version of the script, the per-domain `token_share` values are halved; the token counts are correct.)

![Main effects](docs/main_effects.png)

### Token-budget view

Counts translate into very different token budgets, because code examples are long and instruction examples short:

| Run | Total tokens | vs R1 | Instruction / Math / Code token share | IFEval | Avg |
|---|---:|---:|---|---:|---:|
| R1 | 10.2M | — | 9.2% / 13.2% / 77.7% | 79.89 | 72.24 |
| R2 | 9.0M | −12% | 36.0% / 14.9% / 49.1% | 75.13 | 69.80 |
| R3 | 8.0M | −21% | 11.6% / 33.5% / 54.9% | 76.38 | 70.48 |
| R4 | 13.9M | +36% | 23.4% / 19.4% / 57.2% | 77.01 | 70.75 |

Two observations. First, about 0.9M instruction tokens (9% of the budget) were enough: IFEval did not rise with
instruction share, and the run with four times as many instruction tokens (R2) scored lowest. Second, the largest
budget (R4, 36% more tokens than R1) scored below R1 on average (70.75 vs 72.24) and beat it only on MBPP, by 0.4 points; so in this range adding data was not a
reliable way to buy accuracy. These are re-descriptions of the same four runs, not extra evidence: token share,
total budget and the aliased interactions all move together, so neither observation identifies a cause. A follow-up
that holds total tokens fixed while varying shares would separate allocation from scale.

### Findings

- **The mixture matters less than it seems.** Every main effect lies within or at the edge of the seed band for its own
  benchmark. Seed sensitivity also differs by benchmark (±2.7 on IFEval, ±0.6 on MATH-500, ±0.4 on MBPP), so a single
  noise threshold for all tasks would be misleading.
- **More instruction data gave no observable benefit** (−2.1 IFEval when going from 3K to 10.2K). This is consistent
  with early saturation of general instruction data, though aliasing and noise prevent a causal claim.
- **Repeating math data does not substitute for new math data.** Doubling GSM8K exposure did not improve MATH-500
  (−0.8). The project followed this lead: replacing part of GSM8K with harder competition-style problems at a matched
  token budget later raised MATH-500 by about 10 points.
- **The apparent code → IFEval transfer (+2.7) is the same size as the IFEval seed difference**, so it is not evidence
  of cross-task transfer.
- **Learning rate has a cliff, not a slope.** 1e-4 to 4e-4 perform alike; 6e-4 drops IFEval by 5.7 and MATH-500 by 4.0,
  well outside the seed band. A second epoch did not help.
- **Most run-to-run variation comes from the seed, not the platform.** An exact rerun of R1 (same seed, same examples)
  moved IFEval by 0.3 points; a new seed, which also re-samples the training rows, moved it by 2.7. Part of R1's top
  IFEval score is therefore a favorable draw (T0, same configuration, scored 77.2). The configuration still ranks first
  on average across its three runs.

### Limitations

One seed per configuration and a single seed replicate (a reference point, not a noise estimate); aliased main
effects; configuration selection on public benchmarks; rule coverage limited to parseable constraints. With more
budget, the first additions would be multi-seed replicates of the factorial and an evaluation set that played no
part in selection.

---

## Implementation

`sft/sft_ab.py` covers the experiment loop, from frozen data to evaluated checkpoint:

- **Data integrity.** The input archive is verified against a SHA-256 manifest. Benchmark overlap and cross-pool
  duplicate prompts are re-screened. Examples are rendered with the target chat template and filtered by token length.
- **Controlled mixtures.** Each pool is shuffled with a fixed seed, so runs that differ in size share the same
  examples; a smaller mixture is a prefix of a larger one. Each run records its exact example list, token counts and
  configuration (`results/*_run.json`).
- **Robust training.** Full optimizer state is saved every 100 steps and at the end, and a crashed run resumes from the last
  state. A heartbeat lock prevents double launches, and a cost guard refuses runs above a budget.
- **Standard evaluation.** Uses the standard evaluation harness, with a one-line compatibility patch for the IFEval
  loader (`sft/patch_ifeval.py`; scoring unchanged).

Total compute for the ten runs was about $165 (training estimates in `results/summary.csv`).

## Repository layout

```
data_curation/
  verify_if_pilot_v3.py            constraint extraction + verification (the audit)
  prepare_if_pilot.py, prepare_if_holdout.py, prepare_persona_full.py
  analyze_if_audit_v2.py           audit summaries
  build_instruction_strict_full.py strict selection (10,220 rows)
  build_instruction_ab.py          strict vs relaxed A/B sets
  cleaning.py                      Tülu-3 loading, schema checks, exact de-duplication
  build_instruction_training.py, validate_jsonl.py, inspect_sample.py
  configs/                         selection and A/B configs with counts and SHA-256 hashes
sft/
  sft_ab.py                        prepare / plan / train / eval / report
  patch_ifeval.py                  IFEval loader compatibility patch
  colab_notebook.ipynb             driver notebook (outputs cleared)
results/                           per-run configs, full evaluation outputs, summary.csv
docs/                              figures and make_figures.py
```

## Reproducing

**1. Environment** (Python 3.11; versions pinned by the evaluation harness):

```bash
git clone https://github.com/yuan-pu/cps375-575-mini-project eval-harness   # evaluation code + pinned requirements
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r eval-harness/requirements.txt  # tinker 0.39.0, tinker-cookbook 0.6.1, inspect-evals
.venv/bin/python sft/patch_ifeval.py      # IFEval loader fix; prints "patched" or "already patched"
export TINKER_API_KEY=...                 # never commit the key
```

The audit scripts in `data_curation/` additionally need [IFBench](https://github.com/allenai/IFBench) installed
(for its `instructions_registry`) and the `datasets` library.

**2. Data.** The SFT runs read the cleaned multi-task archive `NLP_Final_Cleaned_Datasets.zip` (instruction, GSM8K and
code pools; not redistributed here). `prepare` checks every file against the archive's SHA-256 manifest and stops on any
mismatch.

**3. Train and evaluate** (from the repository root):

```bash
PY=.venv/bin/python
$PY sft/sft_ab.py --work sft_work prepare --zip NLP_Final_Cleaned_Datasets.zip --code-pool 20000   # no Tinker cost
$PY sft/sft_ab.py --work sft_work plan  --name R1 --instruction-n 3000 --math-repeat 1 --code-n 18000  # rows, tokens, cost
$PY sft/sft_ab.py --work sft_work train --name R1 --instruction-n 3000 --math-repeat 1 --code-n 18000 \
    --lr 2e-4 --seed 42 --execute --max-spend 25                                                   # ~ $15, ~75 min
$PY sft/sft_ab.py --work sft_work eval  --name R1 --repo eval-harness                               # ~ $0.6
$PY sft/sft_ab.py --work sft_work report
$PY docs/make_figures.py
```

Re-running the same `train` command after an interruption resumes from the last saved training state.
Other runs: R2 `--instruction-n 0 --code-n 10000`; R3 `--math-repeat 2 --code-n 10000`;
R4 `--instruction-n 0 --math-repeat 2`; T0 `--seed 7`; T1–T3 `--lr 1e-4 / 4e-4 / 6e-4`; T4 `--epochs 2`
(`--instruction-n 0` uses all instruction rows). `sft/colab_notebook.ipynb` runs the same commands from Colab, and
`sft/test_resume.py` checks the resume logic offline with a fake client.

## Context and credits

This repository is my part of a four-person team project in Duke CS 375 (Natural Language Processing, Fall 2026).
I did the instruction-data audit and selection, designed the A/B test, and built and ran the SFT pipeline and all
experiments above. Teammates cleaned the code and GSM8K pools, ran the A/B training, and built the team's final
checkpoint on the R1 configuration: they replaced part of GSM8K with harder math data, then applied GRPO
(76.6 average). That later work is theirs and is not included here.

Built on [tinker-cookbook](https://github.com/thinking-machines-lab/tinker-cookbook) (chat renderer, datum conversion),
[IFBench](https://github.com/allenai/IFBench) verifiers and [Tülu 3](https://arxiv.org/abs/2411.15124) data.
Dong et al., *How Abilities in Large Language Models are Affected by Supervised Fine-tuning Data Composition*,
ACL 2024. Code was written with AI coding assistance; the research questions, experimental design and analysis are mine.
