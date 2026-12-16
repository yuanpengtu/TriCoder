"""Advantage normalization variants for the stage-2 ablations.

EasyR1's GRPO standardizes each response's score within its group of eight:
(r - group mean) / (group std + 1e-6). The reward is a continuous DINOv2
similarity, so a group of nearly identical renders has a std of a few
thousandths, and those differences become full-size advantages. Variants, set
by VINCICODER_ADV_NORM (unset: GRPO, nothing installed):
- batch: the group mean over the std of every score in the batch (Lite PPO,
  arXiv:2508.08221);
- task: the group mean over the std of the scores of the response's task
  family. R and FigCodeBench-worded LaTeX and Python pool into one family
  (fcb), so each family has many groups per batch.
VINCICODER_ADV_TASK_BALANCE=1 also scales each family's advantages by the
batch's mean response length over the family's. Under EasyR1's token-mean loss
a family then weighs by its share of responses instead of its share of tokens
(3D programs are several times longer than 2D ones).

The vendored EasyR1 stays unmodified: install() replaces
verl.trainer.ray_trainer.compute_advantage in the Runner process.
"""

from __future__ import annotations

import json
import os

MODES = ("batch", "task")
FAMILIES = {"2d": "2d", "3d": "3d", "r": "fcb", "fcb_latex": "fcb", "fcb_python": "fcb"}
EPS = 1e-6  # EasyR1's


def settings() -> tuple[str | None, bool]:
    mode = os.environ.get("VINCICODER_ADV_NORM") or None
    if mode not in (None, *MODES):
        raise ValueError(f"VINCICODER_ADV_NORM must be one of {MODES}")
    return mode, os.environ.get("VINCICODER_ADV_TASK_BALANCE") == "1"


def advantages(scores, uids, families, lengths, mode, balance):
    """One advantage per response; mode None is EasyR1's GRPO."""
    import torch

    scores = torch.as_tensor(scores, dtype=torch.float32)
    lengths = torch.as_tensor(lengths, dtype=torch.float32)

    def members(keys):
        indices: dict = {}
        for index, key in enumerate(keys):
            indices.setdefault(key, []).append(index)
        return [torch.tensor(value) for value in indices.values()]

    centered, scale = torch.empty_like(scores), torch.empty_like(scores)
    for group in members(uids):
        if len(group) < 2:
            raise ValueError("GRPO needs rollout.n > 1")
        centered[group] = scores[group] - scores[group].mean()
        scale[group] = scores[group].std()
    if mode == "batch":
        scale[:] = scores.std()
    elif mode == "task":
        for family in members(families):
            scale[family] = scores[family].std()
    result = centered / (scale + EPS)
    if balance:
        for family in members(families):
            result[family] *= lengths.mean() / lengths[family].mean()
    return result


def install() -> None:
    """Called in the Runner process (ViRLRunner.run); a no-op for GRPO."""
    mode, balance = settings()
    if mode is None and not balance:
        return
    from verl.trainer import ray_trainer
    from tricoder.rewards.grpo_reward import route, THREE_D

    def compute_advantage(data, adv_estimator, gamma=1.0, lam=1.0):
        if adv_estimator != "grpo":
            raise ValueError("the advantage variants replace GRPO only")
        batch, mask = data.non_tensor_batch, data.batch["response_mask"]
        families = [
            FAMILIES[route(str(problem), str(truth).startswith(THREE_D))]
            for problem, truth in zip(batch["prompt_str"], batch["ground_truth"])
        ]
        lengths = mask.sum(-1).float().cpu()
        values = advantages(
            data.batch["token_level_rewards"].sum(-1).tolist(),
            list(batch["uid"]),
            families,
            lengths,
            mode,
            balance,
        )
        data.batch["advantages"] = values.to(mask.device).unsqueeze(-1) * mask
        data.batch["returns"] = data.batch["advantages"]
        summary = {"mode": mode or "group", "balance": balance}
        for family in sorted(set(families)):
            chosen = [i for i, name in enumerate(families) if name == family]
            summary[family] = {
                "n": len(chosen),
                "token_share": float(lengths[chosen].sum() / lengths.sum()),
                "abs_advantage": float(values[chosen].abs().mean()),
            }
        print(json.dumps({"advantage_families": summary}), flush=True)
        return data

    ray_trainer.compute_advantage = compute_advantage
