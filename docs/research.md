# How to interpret the GRPO results

The [comparison table](../README.md#what-changed-after-training) asks two
questions about each checkpoint. The columns differ in both decoding and
baseline, so subtracting one from the other cannot isolate a capability gain.

## From checkpoints to estimates

Train a correctness-reward arm and, where available, a random-reward arm with
matching seeds. Record the model and dataset revisions, configuration, commit,
dependencies and decoding settings. Freeze each set of answers in a
`CompletionSet` before grading on CPU. Keep skips, malformed records and
parse failures visible. Use held-out scores for inference and reward curves
for training diagnostics. Treat fewer than three seeds as preliminary.

**First-try accuracy.** Subtract greedy placebo accuracy from greedy
correctness-reward accuracy within each seed. The 95% Student intervals use
these paired differences. Two-sided paired t-tests on the published arrays
give p = 0.0017 for [GSM8K](../results/seed-placebo-comparison.json)
and p = 0.0154 for [Countdown](../results/countdown/seed-placebo-comparison.json).
These tests treat the problems as fixed. Countdown has only three seed pairs.

**Coverage.** At temperature 0.7, estimate the probability of at least one
correct answer in eight draws from 16 samples per base problem and eight
per trained seed. The original intervals propagate base sampling uncertainty
into the seed-level estimate. Only the same-base follow-up retains the counts
needed to bootstrap the coverage difference across seeds and paired problems.

| Held-out set | Coverage evidence | Per-problem breakdown |
| --- | --- | --- |
| GSM8K, 1,319 problems | [Math base](../results/pass8-multiseed.json) | [GSM8K rates](../results/mechanism.json) |
| Countdown, 192 problems | [General base](../results/countdown/pass8-multiseed.json) | [General model](../results/countdown/mechanism.json) |
| Same Countdown set | [Math base](../results/countdown-math/pass8-multiseed.json) | [Math model](../results/countdown-math/mechanism.json) |

On GSM8K, base pass@8 (94.0%) already exceeds the trained model’s sampled
pass@1 (76.2%). On [renumbered GSM-Symbolic](../results/decontam/FINDINGS.md),
base pass@8 holds at 90.8%. This weakens a simple memorization explanation
without ruling out training overlap. Countdown leaves more room for change
on the general model (base 53.6% → correct 94.6%). On the Math model,
base pass@8 is already 84.8%. Changing the model also changes headroom.

The [per-problem analysis](../src/grpo_decomp/report/mechanism.py) asks how
often the trained model reaches at least 50% sampled accuracy across pooled
seeds on problems where base pass@8 falls below 50%. This accounts for
0.0% of problems on GSM8K and 10.9% on Countdown with the general model.
The denominator is the full test set. This threshold statistic differs from
the average change in pass@8.

## Limits and related work

- **Sampling budget.** Yue et al. find that base models can catch up at larger
  sample budgets. Extending both curves to k = 256 would test whether the
  Countdown difference persists. The chain checker reports 0.0% verifiable-chain coverage,
  so it cannot resolve the lucky-answer concern raised by Wen et al.
- **Placebo mechanism.** Shao et al. attribute gains from random reward to
  clipping. The on-policy runs use one optimizer step per rollout batch.
  The [off-policy placebo](../results/preregistered-results-2026-10.md#off-policy-placebo)
  measured +0.4 pp, 95% CI [-0.8, +1.6] against the base. The
  [retained logs](../results/offpolicy-clip-ratios.json) cover only steps
  450–500 and show clipping on at most 0.015% of tokens. Updates also mixed
  four prompts. A stronger test would make clipping frequent and log it throughout.
- **Scope.** The Qwen study covers one family at 1.5B parameters and 500 steps.
  It cannot speak to longer training such as ProRL. The
  [preregistered comparison](../results/preregistration-2026-10.md) holds
  the base model fixed but lacks a Countdown placebo for that model. Adding
  that arm and repeating across families would address separate uncertainties.

## Esme-214M and the sum shortcut

In a separate [pretraining](https://github.com/adamthuvesen/esme-pretrain/blob/main/docs/retrospective.md)
and [post-training](https://github.com/adamthuvesen/esme-posttrain/blob/main/docs/rlvr-research-report.md)
study, six seed pairs tackled 200 held-out Countdown-Lite problems.
Valid expressions rose by +96.6 pp, 95% CI [+95.9, +97.3] versus placebo,
but 97.7% of real-reward samples simply added the inputs. Every seed
solves the 13 tasks whose targets equal that sum. Across seeds, only one
other problem was solved. The [corrected exploratory analysis](../results/esme-countdown/sampled_decomposition.md)
reports marginal intervals and paired sign-flip tests. None of the three
outcomes cleared the Holm-adjusted 5% threshold.

## Reproduction and extension

Run `make install` first. The [runbook](runbook.md) covers local generation,
offline grading and paid Modal training. The original Qwen checkpoints and
raw generations are external. The repository includes raw Esme completions.

```bash
make help
uv run grpo-study plan
make results-check
uv run grpo-decomp --help
```

`make results-check` checks the figures and reproduces both the historical
and [corrected Esme summaries](../results/esme-countdown/sampled_multiseed_summary.corrected.json).
For a model ID or local checkpoint, follow [generate and grade locally](runbook.md#generate-and-grade-locally).
To register another task, see the [architecture](architecture.md#plug-in-your-own-model-and-task)
and [worked registration](../src/llm_grpo_gains/registration.py).
The [development guide](development.md) covers checks and package boundaries.
The statistical stack includes [eval-audit](https://github.com/adamthuvesen/eval-audit).

## References

- Shao et al., [_DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models_](https://arxiv.org/abs/2402.03300), 2024.
- Guo et al., [_DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning_](https://www.nature.com/articles/s41586-025-09422-z), 2025.
- Yang et al., [_Qwen2.5-Math Technical Report: Toward Mathematical Expert Model via Self-Improvement_](https://arxiv.org/abs/2409.12122), 2024.
- Cobbe et al., [_Training Verifiers to Solve Math Word Problems_](https://arxiv.org/abs/2110.14168), 2021.
- Mirzadeh et al., [_GSM-Symbolic: Understanding the Limitations of Mathematical Reasoning in Large Language Models_](https://arxiv.org/abs/2410.05229), 2024.
- Vendrow et al., [_Do Large Language Model Benchmarks Test Reliability?_](https://arxiv.org/abs/2502.03461), 2025.
- Wen et al., [_Reinforcement Learning with Verifiable Rewards Implicitly Incentivizes Correct Reasoning in Base LLMs_](https://arxiv.org/abs/2506.14245), 2025.
- Chen et al., [_Evaluating Large Language Models Trained on Code_](https://arxiv.org/abs/2107.03374), 2021.
- Yue et al., [_Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?_](https://arxiv.org/abs/2504.13837), 2025.
- Shao et al., [_Spurious Rewards: Rethinking Training Signals in RLVR_](https://arxiv.org/abs/2506.10947), 2025.
- Liu et al., [_ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models_](https://arxiv.org/abs/2505.24864), 2025.
- Pan, [_TinyZero_](https://github.com/Jiayi-Pan/TinyZero), 2025.
