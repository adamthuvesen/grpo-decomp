# grpo-decomp

![License](https://img.shields.io/github/license/adamthuvesen/grpo-decomp) ![Python](https://img.shields.io/badge/python-3.13%2B-blue)

When GRPO improves a model’s score, does it expand what the model can solve,
or make it more likely to produce answers it could already find?

`grpo-decomp` is an evaluation harness for separating these effects. In a
500-step study of Qwen2.5 models, **GSM8K showed mostly elicitation**.
On **Countdown**, training also expanded the set of problems the model could
solve within eight tries.

## What changed after training?

The study trains models with a correctness reward and uses two comparisons
to interpret their held-out scores.

- **Reliability (pass@1).** Does the model get the first answer right more
  often? Compare greedy accuracy against a random-reward placebo, pairing
  runs by training seed.
- **Coverage (pass@8).** How often does at least one of eight sampled answers
  succeed? Compare that probability against the original checkpoint.

Changes are in percentage points with 95% confidence intervals.

| Task | Qwen2.5 base | Seeds | Pass@1 vs placebo | Pass@8 vs base |
| --- | --- | ---: | ---: | ---: |
| [GSM8K](results/FINDINGS.md) | Math-1.5B | 6 | +3.9 [2.3, 5.6] | +0.7 [−0.4, +1.9] |
| [Countdown](results/countdown/FINDINGS.md) | 1.5B | 3 | +46.5 [21.4, 71.6] | +41.0 [35.1, 46.9] |
| [Countdown](results/preregistered-results-2026-10.md#same-base-control) | Math-1.5B | 3 | No placebo | +11.8 [8.3, 15.5] |

The original studies publish aggregates. Only the preregistered Countdown
follow-up retains the per-problem counts needed for a paired coverage interval.

## Could the base model already solve those problems?

On GSM8K, **every newly reliable problem was already within reach**.
On Countdown, the answer depended on which checkpoint we started from.

- **Newly reliable** means accuracy on that problem rose from below 50%
  to at least 50% of sampled answers, pooling trained runs across seeds.
- **Within reach** means the base model had at least a 50% chance of
  solving the problem in eight tries.

| Task | Qwen2.5 base | Newly reliable | Within reach | Beyond reach |
| --- | --- | ---: | ---: | ---: |
| GSM8K | Math-1.5B | 94 | 94 | **0** |
| Countdown | 1.5B | 113 | 92 | **21** |
| Countdown | Math-1.5B | 65 | 64 | **1** |

**Why the gap on Countdown?** On the same 192 puzzles, the Math checkpoint
started with 84.8% coverage, compared with 53.6% for the general model.
That left less room to expand. The Math run had no random-reward placebo.

“Beyond reach” depends on the eight-try budget. More samples could change
the classification, and a correct answer alone cannot verify the reasoning.

## How the harness works

1. **Train** each reward condition across seeds. The `llm_grpo_gains` study
   registers the tasks, rewards and verifiers with the `grpo_decomp` harness.
2. **Sample** the base and trained checkpoints. Each `CompletionSet` freezes
   the problems, answers and run metadata together.
3. **Grade offline** on CPU. The same saved answers support paired
   comparisons, coverage estimates and per-problem analysis.

## Try it on CPU

With Python 3.13+ and `uv`, run these commands from the repository root.

```bash
make install
make demo
```

The demo grades two tiny fixtures without loading a model. Expect 33.3%
and 50% strict accuracy.

For a full reproduction, run `make reproduce-esme`. In this separate
[Esme-214M study](results/esme-countdown/sampled_decomposition.md), 97.7%
of samples from the correctness-reward model simply added the inputs.
The repository includes the raw answers so you can check that shortcut.

## Documentation

- [Research guide](docs/research.md) — Study data, paired tests, limitations and prior work.
- [Reproduce the results](docs/runbook.md#reproduce-published-results) — Check published figures and rebuild summaries from saved answers.
- [Add a model or task](docs/architecture.md#plug-in-your-own-model-and-task) — Use a local checkpoint or register a new task.
- [Development guide](docs/development.md) — Find the module to change and the tests to run.
