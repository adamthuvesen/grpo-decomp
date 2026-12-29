# grpo-decomp

When GRPO improves a model’s score, does it expand what the model can solve, or
just elicit answers it could already find? `grpo-decomp` tests both explanations
by comparing first-try accuracy with the chance of solving a problem in eight samples.

**On GSM8K, the evidence points to elicitation.** Training with a correctness
reward beat random reward on the first try, but eight-sample coverage barely
changed. **On Countdown, coverage grew** even when the experiment used the
same Qwen2.5-Math-1.5B base as GSM8K.

## What changed after training?

Greedy **pass@1** measures first-try accuracy and
uses a random-reward training run as the placebo. Sampled **pass@8** uses the
original checkpoint as the baseline. Changes are in percentage points with 95% CIs.

| Task | Qwen2.5 base | Seeds | Pass@1 vs placebo | Pass@8 vs base |
| --- | --- | ---: | ---: | ---: |
| [GSM8K](results/FINDINGS.md) | Math-1.5B | 6 | +3.9 [2.3, 5.6] | +0.7 [−0.4, +1.9] |
| [Countdown](results/countdown/FINDINGS.md) | 1.5B | 3 | +46.5 [21.4, 71.6] | +41.0 [35.1, 46.9] |
| [Countdown](results/preregistered-results-2026-10.md#same-base-control) | Math-1.5B | 3 | No placebo | +11.8 [8.3, 15.5] |

Only the preregistered Countdown follow-up on the Math model retains paired
per-problem coverage data. The original studies publish aggregates.
A larger sampling budget could change this result,
and a correct answer alone cannot establish that the reasoning was sound.

The [research guide](docs/research.md) traces the estimates to the underlying
data and explains the paired tests, sampling limits and follow-up experiments.

## Try the grader on CPU

With Python 3.13+ and `uv`, run from the repository root.

```bash
make install
make demo
```

The demo grades two tiny committed sets of answers without loading a model.
Expect 33.3% and 50% strict accuracy on the fixtures. To check a full study
from raw completions, run [the Esme reproduction](docs/runbook.md#reproduce-the-esme-result).

[Add a model or task](docs/architecture.md#plug-in-your-own-model-and-task) ·
[Run the experiments](docs/runbook.md#reproduce-published-results) ·
[MIT license](LICENSE)
