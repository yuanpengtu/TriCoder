"""Stage-2 cross-language synergy reward.

The paired pool (stage2_supplement_20261030pair) asks each figure in Python, R
and LaTeX; the three rows share one ground truth (the figure's Python source).
With VINCICODER_XLANG_SYNERGY=λ the runner points EasyR1 at this module's
compute_score, which scores exactly as tricoder.rewards.grpo_reward.compute_score and
then, for FigCodeBench-routed rows (r, fcb_latex, fcb_python), replaces the
visual score v (DINOv2 to the figure) by (1 - λ) v + λ a. a is the rollout's
DINOv2 similarity to the best earlier render of the same figure in another
language whose own v >= TAU, i.e. a render that already draws the figure;
without such a partner a = v and nothing changes. λ = 0 is the control: same
scores, same logged a. Partners come from earlier calls of this worker process
(PARTNERS keeps one downscaled render per figure and language), so a rollout is
never compared with its own step's renders.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading

import tricoder.rewards.grpo_reward as base

TAU = 0.8  # a partner render must already match its figure this well
PARTNER_SIDE = 768  # cached partner renders are downscaled to this longest side
FCB = ("r", "fcb_latex", "fcb_python")
PARTNERS: dict[tuple[str, str], tuple] = {}  # (figure, language): (v, image)
_CAPTURED: dict[tuple[str, str], object] = {}
_LOCK = threading.Lock()  # captures
_PARTNER_LOCK = threading.Lock()
_INSTALLED = False


def synergy() -> float:
    value = float(os.environ.get("VINCICODER_XLANG_SYNERGY", "nan"))
    if not 0 <= value <= 0.5:
        raise ValueError("VINCICODER_XLANG_SYNERGY must be in [0, 0.5]")
    return value


def program(record: dict):
    """(language, code) exactly as reward.compute_score routes and extracts it."""
    from tricoder.rewards import reward as scoring

    problem, response = record["problem"], record["response"]
    if scoring.R_PROMPT.search(problem):
        codes = scoring.R_FENCE.findall(response)
        return ("r", codes[-1]) if codes else None
    for language, prompt, fence in (
        ("fcb_latex", scoring.FCB_LATEX_PROMPT, "latex"),
        ("fcb_python", scoring.FCB_PYTHON_PROMPT, "python"),
    ):
        if prompt.search(problem):
            _, codes = scoring.extract_code(fence, response)
            return (language, codes[-1]) if codes else None
    return None


class Capturing:
    """The reward's renderer, keeping each FigCodeBench render by (language, code)."""

    def __init__(self, renderer):
        self.renderer = renderer

    def __call__(self, language, code):
        image = self.renderer(language, code)
        if language in FCB and image is not None:
            with _LOCK:
                _CAPTURED[(language, code)] = image
        return image


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    runtime = base._runtime

    def wrapped(settings):
        scorer, renderer = runtime(settings)
        return scorer, Capturing(renderer)

    base._runtime = wrapped
    _INSTALLED = True


def apply(out, records, captured, scorer, lam, partners=PARTNERS):
    """Adds xlang_agree/xlang_partner to every row, moves each partnered FCB
    row's overall by 0.9 λ (a - v), then admits this call's renders with v >= TAU
    as partners for later calls. Returns the summary that compute_score logs."""
    rows = []
    for index, record in enumerate(records):
        out[index] = {**out[index], "xlang_agree": 0.0, "xlang_partner": 0.0}
        found = program(record) if isinstance(record.get("ground_truth"), str) else None
        image = captured.get(found) if found else None
        if image is None or out[index].get("infra_failed"):
            continue
        figure = hashlib.sha256(record["ground_truth"].encode()).hexdigest()
        rows.append((index, figure, found[0], image, out[index]["accuracy"]))
    pairs = [
        (index, partners[(figure, other)][1], image)
        for index, figure, language, image, _ in rows
        for other in FCB
        if other != language and (figure, other) in partners
    ]
    agree: dict[int, float] = {}
    if pairs:
        values = scorer([p[1] for p in pairs], [p[2] for p in pairs])
        for (index, _, _), value in zip(pairs, values):
            agree[index] = max(agree.get(index, 0.0), float(value))
    deltas = []
    for index, _, _, _, visual in rows:
        if index in agree:
            delta = 0.9 * lam * (agree[index] - visual)
            overall = out[index]["overall"] + delta
            out[index] = {
                **out[index],
                "overall": overall,
                "raw_overall": overall,
                "xlang_agree": agree[index],
                "xlang_partner": 1.0,
            }
            deltas.append(delta)
    base.mask_render_failures(out, records)  # masked rows: mean of the new group
    for index, figure, language, image, visual in rows:
        if visual >= TAU and visual > partners.get((figure, language), (-1.0,))[0]:
            small = image.copy()
            small.thumbnail((PARTNER_SIDE, PARTNER_SIDE))
            partners[(figure, language)] = (visual, small)
    return {
        "lambda": lam,
        "fcb_rows": len(rows),
        "with_partner": len(agree),
        "agree_mean": sum(agree.values()) / len(agree) if agree else 0.0,
        "delta_mean": sum(deltas) / len(deltas) if deltas else 0.0,
        "partners": len(partners),
    }


def compute_score(reward_inputs, format_weight: float = 0.1, **kwargs):
    lam = synergy()
    install()
    out = base.compute_score(reward_inputs, format_weight=format_weight, **kwargs)
    keys = {program(r) for r in reward_inputs if isinstance(r, dict)} - {None}
    with _LOCK:  # concurrent calls only ever read their own (language, code) keys
        captured = {key: _CAPTURED.pop(key) for key in keys if key in _CAPTURED}
        if len(_CAPTURED) > 20000:
            _CAPTURED.clear()
    with _PARTNER_LOCK:
        summary = apply(out, reward_inputs, captured, base._RUNTIME[1], lam)
    if not all(math.isfinite(row["overall"]) for row in out):
        raise ValueError("synergy produced a non-finite reward")
    print(json.dumps({"xlang_synergy": summary}), flush=True)
    return out
