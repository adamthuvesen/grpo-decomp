# grpo-decomp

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

## Which problems became reliable?

A problem counts as **reliable** when at least half the trained model’s
samples are correct across seeds. The harness then checks whether the base
model already had at least a 50% chance of solving it in eight tries.

### GSM8K · 1,319 math word problems

The Math base model already covered **94.0%** of problems in eight tries.
Every problem that became reliable was already within that reach.

On [GSM-Symbolic](results/decontam/FINDINGS.md), which changes the
numbers in the questions, base coverage held at 90.8%.

### Countdown · 192 arithmetic puzzles

The model must combine a set of numbers to reach a target. The general
base model covered **53.6%** of puzzles. After training, 10.9% of all
puzzles were reliable despite falling below the base coverage threshold.

### What if both tasks use the same model?

The follow-up repeated Countdown with the Math checkpoint used for GSM8K.
It started at 84.8% coverage. Coverage still grew, but only 0.5% of puzzles
were both reliable after training and below the threshold before it.

This comparison lacked a random-reward arm. A larger sampling budget could
also change which problems count as reachable. Correct final answers alone
cannot establish that the reasoning was sound.

## How the harness works

1. **Train** each reward condition across seeds. The `llm_grpo_gains` study
   registers the tasks, rewards and verifiers with the `grpo_decomp` harness.
2. **Sample** the base and trained checkpoints. Each `CompletionSet` freezes
   the problems, answers and run metadata together.
3. **Grade offline** on CPU. The same saved answers support paired
   comparisons, coverage estimates and per-problem analysis.

The [research guide](docs/research.md) links the data, paired tests,
limitations and prior work. The [architecture guide](docs/architecture.md#plug-in-your-own-model-and-task)
shows how to register another task or use a local checkpoint.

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

[Runbook](docs/runbook.md#reproduce-published-results) ·
[Development](docs/development.md) · [MIT license](LICENSE)
