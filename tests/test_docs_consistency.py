"""docs <-> JSON consistency guard for committed headline numbers.

Every load-bearing number quoted in README / research guide / FINDINGS is derived *here* from its
committed JSON artifact and asserted to appear, at quoted precision, in the prose.
This replaces manual grep: regenerate an artifact and a stale doc number fails CI;
edit a doc number away from its source and it fails too.

Adding a headline number to the docs? Add a claim below pointing at its JSON field
so the doc and the artifact can never silently disagree. The match is a normalized
substring (markdown emphasis stripped, U+2212 minus unified to ASCII), so prose
styling is free to change as long as the number is faithful to its source.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from scipy.stats import ttest_rel

_ROOT = Path(__file__).resolve().parents[1]

# Glyphs the prose uses in number phrases; named so expected strings read clearly.
_DELTA = "Δ"
_ARROW = "→"
_TIMES = "\u00d7"  # multiplication sign


def _load(rel: str) -> dict[str, Any]:
    return json.loads((_ROOT / rel).read_text())


def _norm(text: str) -> str:
    """Canonicalize prose for substring matching.

    Unifies the U+2212 minus to ASCII, drops markdown emphasis/code ticks, and
    collapses whitespace. Keeps %, brackets, +, and the Δ / → glyphs so a claim
    can still pin a number to its arm.
    """
    text = text.replace(chr(0x2212), "-")  # U+2212 minus -> ASCII hyphen
    text = re.sub(r"[*`]", "", text)  # markdown bold / italic / inline code
    text = re.sub(r"\s+", " ", text)
    return text


def _pct(x: float, *, sign: bool = False, dp: int = 1) -> str:
    """Percent string at the docs' precision (Python's f-string emits ASCII '-')."""
    return f"{x * 100:+.{dp}f}" if sign else f"{x * 100:.{dp}f}"


_GP = _load("results/pass8-multiseed.json")  # GSM8K pass@8 panel (6 seeds)
_CP8 = _load("results/countdown/pass8-multiseed.json")  # Countdown pass@8 (3 seeds)
_GPL = _load("results/seed-placebo-comparison.json")  # GSM8K placebo (6 seeds)
_CPL = _load("results/countdown/seed-placebo-comparison.json")  # Countdown placebo
_SUM = _load("results/single-seed-controls.json")  # GSM8K seed-0 controls
_MECH = _load("results/mechanism.json")  # GSM8K per-problem migration + length shift
_MECH_CD = _load("results/countdown/mechanism.json")
_SYM = _load("results/decontam/pass8-symbolic.json")  # renumbered (GSM-Symbolic)
_PLAT = _load("results/decontam/pass8-platinum.json")  # cleaned labels (GSM8K-Platinum)
_DECOMP = _load("results/decomposition-multiseed.json")  # 6-seed Holm-corrected controls
_ESME = _load("results/esme-countdown/sampled_multiseed_summary.json")
_OFFP = _load("results/offpolicy-placebo.json")  # off-policy placebo vs base (3 seeds)
_CDM = _load("results/countdown-math/pass8-multiseed.json")  # same-base Countdown (3 seeds)
_MECH_CDM = _load("results/countdown-math/mechanism.json")


def _summary_control_comparison(needle: str) -> dict[str, Any]:
    """The decomposition `comparison` whose control name contains `needle`."""
    for row in _SUM["rows"]:
        if needle in row["control"]:
            return row["comparison"]
    raise KeyError(needle)


def _multiseed_control_row(control: str) -> dict[str, Any]:
    """The 6-seed control row for exactly `control` (decomposition-multiseed.json)."""
    for row in _DECOMP["rows"]:
        if row["control"] == control:
            return row
    raise KeyError(control)


_CTRL_SYMBOLIC = _multiseed_control_row("gsm-symbolic")
_CTRL_PLUS = _multiseed_control_row("gsm-plus")
_CTRL_PLATINUM = _multiseed_control_row("gsm8k-platinum")

_FIND_G = "results/FINDINGS.md"
_FIND_C = "results/countdown/FINDINGS.md"
_FIND_D = "results/decontam/FINDINGS.md"
_FIND_E = "results/esme-countdown/sampled_decomposition.md"
_README = "README.md"
_GUIDE = "docs/research.md"
_PREREG = "results/preregistered-results-2026-10.md"

_ESME_EFFECTS = _ESME["effects"]

# (claim_id, doc, expected substring derived from the JSON above).
_CLAIMS: list[tuple[str, str, str]] = [
    *(
        (
            f"guide.{name}-paired-test",
            _GUIDE,
            f"p = {ttest_rel(panel['per_seed_correct_acc'], panel['per_seed_random_acc']).pvalue:.4f}",
        )
        for name, panel in (("gsm", _GPL), ("countdown", _CPL))
    ),
    *(
        (
            f"readme.{name}-counts",
            _README,
            f"| {task} | {model} | {within + beyond} | {within} | {beyond} |",
        )
        for name, task, model, data in (
            ("gsm", "GSM8K", "Math-1.5B", _MECH),
            ("cd", "Countdown", "1.5B", _MECH_CD),
            ("cdm", "Countdown", "Math-1.5B", _MECH_CDM),
        )
        for within in [round(data["n_problems"] * data["frac_migrated_to_reliable"])]
        for beyond in [round(data["n_problems"] * data["frac_new_capability"])]
    ),
    ("readme.cd-reach", _README, f"compared with {_pct(_CP8['base_passk'])}% for the general"),
    ("readme.cdm-reach", _README, f"started with {_pct(_CDM['base_passk'])}% coverage"),
    ("readme.esme", _README, f"{_pct(_ESME['arms']['correct']['sum_template_rate'])}% of samples"),
    # -- GSM8K placebo (seed-placebo-comparison.json) --
    (
        "gsm.placebo",
        _FIND_G,
        f"{_pct(_GPL['mean_delta'], sign=True)} pp, 95% CI "
        f"[{_pct(_GPL['ci_low'])}, {_pct(_GPL['ci_high'])}]",
    ),
    (
        "readme.gsm-placebo",
        _README,
        f"{_pct(_GPL['mean_delta'], sign=True)} [{_pct(_GPL['ci_low'])}, {_pct(_GPL['ci_high'])}]",
    ),
    (
        "xtab.gsm-placebo",
        _FIND_C,
        f"{_pct(_GPL['mean_delta'], sign=True)} pp "
        f"[{_pct(_GPL['ci_low'])}, {_pct(_GPL['ci_high'])}]",
    ),
    # -- GSM8K pass@8 (pass8-multiseed.json) --
    (
        "gsm.base-pass8",
        _FIND_G,
        f"{_pct(_GP['base_passk'])}% "
        f"[{_pct(_GP['base_passk_ci_low'])}, {_pct(_GP['base_passk_ci_high'])}]",
    ),
    (
        "gsm.correct-pass8",
        _FIND_G,
        f"{_pct(_GP['mean_correct_passk'])}% "
        f"[{_pct(_GP['correct_passk_ci_low'])}, {_pct(_GP['correct_passk_ci_high'])}]",
    ),
    ("gsm.delta-point", _FIND_G, f"{_DELTA} {_pct(_GP['delta'], sign=True)} pp"),
    (
        "gsm.delta-propagated",
        _FIND_G,
        f"[{_pct(_GP['delta_propagated_ci_low'], sign=True)}, "
        f"{_pct(_GP['delta_propagated_ci_high'], sign=True)}]",
    ),
    (
        "gsm.delta-seedlevel",
        _FIND_G,
        f"[{_pct(_GP['delta_ci_low'], sign=True)}, {_pct(_GP['delta_ci_high'], sign=True)}]",
    ),
    ("guide.gsm-base-pass8", _GUIDE, f"base pass@8 ({_pct(_GP['base_passk'])}%)"),
    ("guide.gsm-correct-pass1", _GUIDE, f"sampled pass@1 ({_pct(_GP['mean_correct_pass1'])}%)"),
    ("readme.gsm-delta", _README, f"{_pct(_GP['delta'], sign=True)} ["),
    (
        "readme.gsm-delta-ci",
        _README,
        f"[{_pct(_GP['delta_propagated_ci_low'], sign=True)}, "
        f"{_pct(_GP['delta_propagated_ci_high'], sign=True)}]",
    ),
    (
        "xtab.gsm-delta",
        _FIND_C,
        f"{_pct(_GP['delta'], sign=True)} pp "
        f"[{_pct(_GP['delta_propagated_ci_low'], sign=True)}, "
        f"{_pct(_GP['delta_propagated_ci_high'], sign=True)}]",
    ),
    (
        "xtab.gsm-base-correct",
        _FIND_C,
        f"{_pct(_GP['base_passk'])} {_ARROW} {_pct(_GP['mean_correct_passk'])}",
    ),
    # -- CoT-gated pass@k: chain coverage 0 -> uninformative (pass8-multiseed.json) --
    (
        "cot.gsm-chain-coverage",
        _FIND_G,
        f"chain coverage is {_pct(_GP['base_chain_coverage'])}%",
    ),
    ("cot.gsm-cot-passk", _FIND_G, f"is {_pct(_GP['base_cot_passk'])}% for base and correct"),
    (
        "cot.guide-coverage",
        _GUIDE,
        f"{_pct(_GP['base_chain_coverage'])}% verifiable-chain coverage",
    ),
    (
        "cot.cd-chain-coverage",
        _FIND_C,
        f"chain coverage is {_pct(_CP8['base_chain_coverage'])}%",
    ),
    ("cot.cd-cot-passk", _FIND_C, f"CoT-gated pass@8 is {_pct(_CP8['base_cot_passk'])}% for both"),
    # -- Mechanism: per-problem migration + length shift (mechanism.json) --
    (
        "mech.gsm-base-reliable",
        _FIND_G,
        f"already solves {_pct(_MECH['frac_base_already_reliable'])}%",
    ),
    ("mech.gsm-migrated", _FIND_G, f"makes {_pct(_MECH['frac_migrated_to_reliable'])}% reliable"),
    ("mech.gsm-new", _FIND_G, f"{_pct(_MECH['frac_new_capability'])}% genuinely new"),
    (
        "mech.gsm-share",
        _FIND_G,
        f"{_pct(_MECH['migration_share_of_gain'], dp=0)}% of the added reliability is migration",
    ),
    (
        "mech.gsm-length",
        _FIND_G,
        f"{_MECH['base_mean_words']:.0f} {_ARROW} {_MECH['correct_mean_words']:.0f} words",
    ),
    (
        "mech.cd-base-reliable",
        _FIND_C,
        f"on the first try ({_pct(_MECH_CD['frac_base_already_reliable'])}%)",
    ),
    (
        "mech.cd-migrated",
        _FIND_C,
        f"makes {_pct(_MECH_CD['frac_migrated_to_reliable'])}% of problems reliable",
    ),
    ("mech.cd-new", _FIND_C, f"{_pct(_MECH_CD['frac_new_capability'])}% genuinely new"),
    (
        "mech.cd-length",
        _FIND_C,
        f"{_MECH_CD['base_mean_words']:.0f} {_ARROW} {_MECH_CD['correct_mean_words']:.0f} words",
    ),
    (
        "mech.guide-gsm-new",
        _GUIDE,
        f"{_pct(_MECH['frac_new_capability'])}% of problems on GSM8K",
    ),
    ("mech.guide-cd-new", _GUIDE, f"{_pct(_MECH_CD['frac_new_capability'])}% on Countdown"),
    # -- Decontamination (decontam/pass8-{symbolic,platinum}.json) --
    (
        "decontam.test-base-pass8",  # the gsm8k-test reference row traces to the published panel
        _FIND_D,
        f"{_pct(_GP['base_passk'])}% "
        f"[{_pct(_GP['base_passk_ci_low'])}, {_pct(_GP['base_passk_ci_high'])}]",
    ),
    (
        "decontam.sym-base-pass8",
        _FIND_D,
        f"{_pct(_SYM['base_passk'])}% "
        f"[{_pct(_SYM['base_passk_ci_low'])}, {_pct(_SYM['base_passk_ci_high'])}]",
    ),
    ("decontam.sym-base-pass1", _FIND_D, f"| {_pct(_SYM['base_pass1'])}% |"),
    ("decontam.sym-correct-pass1", _FIND_D, f"| {_pct(_SYM['mean_correct_pass1'])}% |"),
    (
        "decontam.sym-delta",
        _FIND_D,
        f"{_pct(_SYM['delta'], sign=True)} "
        f"[{_pct(_SYM['delta_propagated_ci_low'], sign=True)}, "
        f"{_pct(_SYM['delta_propagated_ci_high'], sign=True)}]",
    ),
    (
        "decontam.plat-base-pass8",
        _FIND_D,
        f"{_pct(_PLAT['base_passk'])}% "
        f"[{_pct(_PLAT['base_passk_ci_low'])}, {_pct(_PLAT['base_passk_ci_high'])}]",
    ),
    (
        "decontam.plat-delta",
        _FIND_D,
        f"{_pct(_PLAT['delta'], sign=True)} "
        f"[{_pct(_PLAT['delta_propagated_ci_low'], sign=True)}, "
        f"{_pct(_PLAT['delta_propagated_ci_high'], sign=True)}]",
    ),
    # the main FINDINGS section-2 decontam bullet quotes both pass@8 envelopes
    ("decontam.gsm-sym-envelope", _FIND_G, f"{_pct(_SYM['base_passk'])}%"),
    ("decontam.gsm-plat-envelope", _FIND_G, f"{_pct(_PLAT['base_passk'])}%"),
    ("decontam.guide-envelope", _GUIDE, f"base pass@8 holds at {_pct(_SYM['base_passk'])}%"),
    # -- Countdown placebo (countdown/seed-placebo-comparison.json) --
    (
        "countdown.placebo",
        _FIND_C,
        f"{_pct(_CPL['mean_delta'], sign=True)} pp, 95% CI "
        f"[{_pct(_CPL['ci_low'])}, {_pct(_CPL['ci_high'])}]",
    ),
    (
        "xtab.cd-placebo",
        _FIND_C,
        f"{_pct(_CPL['mean_delta'], sign=True)} pp "
        f"[{_pct(_CPL['ci_low'])}, {_pct(_CPL['ci_high'])}]",
    ),
    ("readme.cd-placebo-point", _README, f"{_pct(_CPL['mean_delta'], sign=True)} ["),
    ("readme.cd-placebo-ci", _README, f"[{_pct(_CPL['ci_low'])}, {_pct(_CPL['ci_high'])}]"),
    # -- Countdown pass@8 (countdown/pass8-multiseed.json) --
    (
        "countdown.base-pass8",
        _FIND_C,
        f"{_pct(_CP8['base_passk'])}% "
        f"[{_pct(_CP8['base_passk_ci_low'])}, {_pct(_CP8['base_passk_ci_high'])}]",
    ),
    (
        "countdown.correct-pass8",
        _FIND_C,
        f"{_pct(_CP8['mean_correct_passk'])}% "
        f"[{_pct(_CP8['correct_passk_ci_low'])}, {_pct(_CP8['correct_passk_ci_high'])}]",
    ),
    ("countdown.delta-point", _FIND_C, f"{_DELTA} {_pct(_CP8['delta'], sign=True)} pp"),
    (
        "countdown.delta-propagated",
        _FIND_C,
        f"[{_pct(_CP8['delta_propagated_ci_low'], sign=True)}, "
        f"{_pct(_CP8['delta_propagated_ci_high'], sign=True)}]",
    ),
    (
        "countdown.delta-seedlevel",
        _FIND_C,
        f"seed-level [{_pct(_CP8['delta_ci_low'])}, {_pct(_CP8['delta_ci_high'])}]",
    ),
    (
        "xtab.cd-delta",
        _FIND_C,
        f"{_pct(_CP8['delta'], sign=True)} pp "
        f"[{_pct(_CP8['delta_propagated_ci_low'], sign=True)}, "
        f"{_pct(_CP8['delta_propagated_ci_high'], sign=True)}]",
    ),
    (
        "xtab.cd-base-correct",
        _FIND_C,
        f"{_pct(_CP8['base_passk'])} {_ARROW} {_pct(_CP8['mean_correct_passk'])}",
    ),
    (
        "readme.cd-delta",
        _README,
        f"{_pct(_CP8['delta'], sign=True)} "
        f"[{_pct(_CP8['delta_propagated_ci_low'])}, {_pct(_CP8['delta_propagated_ci_high'])}]",
    ),
    (
        "guide.cd-base-correct",
        _GUIDE,
        f"base {_pct(_CP8['base_passk'])}% {_ARROW} correct {_pct(_CP8['mean_correct_passk'])}%",
    ),
    # The Esme result page is generated and checked as a complete artifact below.
    (
        "esme.guide-valid_rate",
        _GUIDE,
        f"{_pct(_ESME_EFFECTS['valid_rate']['mean_delta'], sign=True)} pp, 95% CI "
        f"[{_pct(_ESME_EFFECTS['valid_rate']['ci_low'], sign=True)}, "
        f"{_pct(_ESME_EFFECTS['valid_rate']['ci_high'], sign=True)}]",
    ),
    (
        "esme.guide-sum-template",
        _GUIDE,
        f"{_pct(_ESME['arms']['correct']['sum_template_rate'])}% of real-reward samples",
    ),
    ("esme.guide-sum-tasks", _GUIDE, f"solves the {_ESME['n_sum_target_problems']} tasks whose"),
    # -- Pre-registered follow-ups (offpolicy-placebo.json, countdown-math/) --
    *(
        (
            f"{claim}.offpolicy-delta",
            doc,
            f"{_pct(_OFFP['mean_delta'], sign=True)} pp, 95% CI "
            f"[{_pct(_OFFP['ci_low'], sign=True)}, {_pct(_OFFP['ci_high'], sign=True)}]",
        )
        for claim, doc in (("guide", _GUIDE), ("prereg", _PREREG))
    ),
    (
        "readme.cdm-delta",
        _README,
        f"{_pct(_CDM['delta'], sign=True)} "
        f"[{_pct(_CDM['delta_paired_ci_low'])}, {_pct(_CDM['delta_paired_ci_high'])}]",
    ),
    (
        "prereg.cdm-delta",
        _PREREG,
        f"{_pct(_CDM['delta'], sign=True)} pp, paired 95% CI "
        f"[{_pct(_CDM['delta_paired_ci_low'])}, {_pct(_CDM['delta_paired_ci_high'])}]",
    ),
    ("prereg.cdm-base-pass8", _PREREG, f"| base pass@8 | 53.6% | {_pct(_CDM['base_passk'])}% |"),
    ("prereg.cdm-new", _PREREG, f"{_pct(_MECH_CDM['frac_new_capability'])}% of problems"),
    ("guide.cdm-base-pass8", _GUIDE, f"base pass@8 is already {_pct(_CDM['base_passk'])}%"),
    (
        "countdown.cdm-delta",
        _FIND_C,
        f"{_pct(_CDM['delta'], sign=True)} pp (paired CI "
        f"[{_pct(_CDM['delta_paired_ci_low'])}, {_pct(_CDM['delta_paired_ci_high'])}])",
    ),
    ("countdown.cdm-new", _FIND_C, f"{_pct(_MECH_CDM['frac_new_capability'])}% new capability"),
    (
        "prereg.cdm-migration",
        _PREREG,
        f"{_pct(_MECH_CDM['migration_share_of_gain'], dp=0)}% of the added",
    ),
    ("prereg.cdm-ratio", _PREREG, f"about {_CP8['delta'] / _CDM['delta']:.1f}{_TIMES} smaller"),
    ("prereg.offpolicy-base", _PREREG, f"base model at {_pct(_OFFP['base_acc'])}%"),
    (
        "prereg.offpolicy-seeds",
        _PREREG,
        "Per seed: " + ", ".join(_pct(d, sign=True) for d in _OFFP["per_seed_delta"]) + " pp",
    ),
    *(
        (
            f"prereg.headroom-{name}",
            _PREREG,
            f"| {_pct(panel['base_passk'])}% | {_pct(panel['delta'], sign=True)} pp | "
            f"{panel['delta'] / (1 - panel['base_passk']) * 100:.0f}% |",
        )
        for name, panel in (("gsm8k", _GP), ("cdm", _CDM), ("countdown", _CP8))
    ),
    (
        "ctrl6.symbolic",
        _FIND_G,
        f"{_pct(_CTRL_SYMBOLIC['mean_delta'], sign=True)} | "
        f"[{_pct(_CTRL_SYMBOLIC['ci_low'])}, {_pct(_CTRL_SYMBOLIC['ci_high'])}] | "
        f"{_CTRL_SYMBOLIC['p_value_holm']:.3g}",
    ),
    (
        "ctrl6.plus",
        _FIND_G,
        f"{_pct(_CTRL_PLUS['mean_delta'], sign=True)} | "
        f"[{_pct(_CTRL_PLUS['ci_low'])}, {_pct(_CTRL_PLUS['ci_high'])}] | "
        f"{_CTRL_PLUS['p_value_holm']:.3g}",
    ),
    (
        "ctrl6.platinum",
        _FIND_G,
        f"{_pct(_CTRL_PLATINUM['mean_delta'], sign=True)} | "
        f"[{_pct(_CTRL_PLATINUM['ci_low'])}, {_pct(_CTRL_PLATINUM['ci_high'])}] | "
        f"{_CTRL_PLATINUM['p_value_holm']:.3g}",
    ),
    (
        "ctrl6.symbolic-regression",
        _FIND_G,
        f"{_pct(_CTRL_SYMBOLIC['per_seed_delta'][0], sign=True)} {_ARROW} "
        f"{_pct(_CTRL_SYMBOLIC['mean_delta'], sign=True)}",
    ),
    (
        "ctrl6.plus-regression",
        _FIND_G,
        f"{_pct(_CTRL_PLUS['per_seed_delta'][0], sign=True)} {_ARROW} "
        f"{_pct(_CTRL_PLUS['mean_delta'], sign=True)}",
    ),
    (
        "ctrl6.platinum-regression",
        _FIND_G,
        f"{_pct(_CTRL_PLATINUM['per_seed_delta'][0], sign=True)} {_ARROW} "
        f"{_pct(_CTRL_PLATINUM['mean_delta'], sign=True)}",
    ),
    (
        "control.format",
        _FIND_G,
        f"format contributes {_pct(_summary_control_comparison('format')['delta'], sign=True)}",
    ),
    (
        "control.contamination-drop",
        _FIND_G,
        f"Base drops {_pct(_summary_control_comparison('raw gain')['accuracy_a'], dp=0)}% "
        f"{_ARROW} {_pct(_summary_control_comparison('gsm-symbolic')['accuracy_a'], dp=0)}%",
    ),
]

_DOC_TEXT = {doc: _norm((_ROOT / doc).read_text()) for doc in {c[1] for c in _CLAIMS}}


@pytest.mark.parametrize(("claim_id", "doc", "expected"), _CLAIMS, ids=[c[0] for c in _CLAIMS])
def test_doc_number_traces_to_json(claim_id: str, doc: str, expected: str) -> None:
    assert _norm(expected) in _DOC_TEXT[doc], (
        f"[{claim_id}] {doc} is missing the JSON-derived string {_norm(expected)!r}. "
        "Either the prose drifted from its artifact, or the artifact was regenerated "
        "without updating the doc."
    )


def test_esme_report_is_generated_from_corrected_evidence() -> None:
    from llm_grpo_gains.esme_analysis import SampledDecomposition, render_report

    summary = SampledDecomposition.model_validate_json(
        (_ROOT / "results/esme-countdown/sampled_multiseed_summary.corrected.json").read_text()
    )
    assert (_ROOT / _FIND_E).read_text() == render_report(summary)
