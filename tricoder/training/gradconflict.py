"""Gradient-conflict diagnostic.

With VINCICODER_GRAD_CONFLICT=1 the Runner's compute_advantage tags each
rollout with one of six groups: its family (2d, 3d, fcb; tricoder.training.
advantage.FAMILIES) times one of two halves of the prompts, split by a hash of
the GRPO uid. In every actor worker, update_policy then backpropagates one
rollout at a time (the runner turns dynamic batching off) and adds each
gradient to its group's buffer. Per FSDP unit (one decoder layer, the vision
tower blocks, the embeddings...) the 6 x 6 matrix of dot products between the
group gradients is all-reduced, and rank 0 prints it as one `grad_conflict`
JSON line. The buffers' sum, the unchanged full gradient, is then applied as
usual. Between families the cosines say whether their gradients conflict; the
same family's two halves give the noise baseline.

The vendored EasyR1 stays unmodified: install_runner() wraps
verl.trainer.ray_trainer.compute_advantage in the Runner process and
worker_class() installs install_worker() in each actor worker process.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import os
from collections import defaultdict

GROUPS = ("2d", "3d", "fcb")
_INSTALLED = False


def enabled() -> bool:
    return os.environ.get("VINCICODER_GRAD_CONFLICT") == "1"


def group_ids(families: list[str], uids: list[str]) -> list[int]:
    """family + 3 * half: 0-2 the first half's 2d/3d/fcb, 3-5 the second's."""
    return [
        GROUPS.index(family)
        + 3 * (int(hashlib.sha256(str(uid).encode()).hexdigest(), 16) % 2)
        for family, uid in zip(families, uids)
    ]


def summary(names: list[str], dots) -> dict:
    """Cosines from the all-reduced dot products (units x 6 x 6): between the
    families within each half, and each family's half-vs-half baseline."""
    import torch

    def cosines(matrix):
        norms = matrix.diagonal().clamp_min(0).sqrt()
        return matrix / (norms[:, None] * norms[None, :]).clamp_min(1e-30)

    total = cosines(dots.sum(0))
    pairs = {
        f"{a}-{b}": [float(total[i + h, j + h]) for h in (0, 3)]
        for i, a in enumerate(GROUPS)
        for j, b in enumerate(GROUPS)
        if i < j
    }
    baseline = {g: float(total[i, i + 3]) for i, g in enumerate(GROUPS)}
    units = {
        name: [[float(x) for x in row] for row in cosines(matrix)]
        for name, matrix in zip(names, dots)
    }
    return {
        "groups": [f"{g}{half}" for half in ("A", "B") for g in GROUPS],
        "between_families": pairs,
        "same_family_halves": baseline,
        "norms": [float(x) for x in torch.diagonal(dots.sum(0)).clamp_min(0).sqrt()],
        "unit_cosines": units,
    }


def install_runner() -> None:
    """Tag every rollout with its group (no-op unless enabled())."""
    if not enabled():
        return
    import torch
    from verl.trainer import ray_trainer
    from tricoder.training.advantage import FAMILIES
    from tricoder.rewards.grpo_reward import route, THREE_D

    original = ray_trainer.compute_advantage

    @functools.wraps(original)
    def compute_advantage(data, *args, **kwargs):
        data = original(data, *args, **kwargs)
        batch = data.non_tensor_batch
        families = [
            FAMILIES[route(str(problem), str(truth).startswith(THREE_D))]
            for problem, truth in zip(batch["prompt_str"], batch["ground_truth"])
        ]
        data.batch["grad_group"] = torch.tensor(
            group_ids(families, list(batch["uid"])),
            device=data.batch["advantages"].device,
        )
        return data

    ray_trainer.compute_advantage = compute_advantage


def take_grads(params, buffers, group: int) -> None:
    """Move every parameter's gradient into the group's buffers."""
    for index, param in enumerate(params):
        if param.grad is not None:
            if buffers[group][index] is None:
                buffers[group][index] = param.grad.detach().clone()
            else:
                buffers[group][index].add_(param.grad)
            param.grad = None


def finish(params, buffers):
    """Per parameter, the 6 x 6 dot products of the group gradients (float64,
    on CPU); each parameter's gradient becomes the buffers' sum again."""
    import torch

    dots = torch.zeros(len(params), 6, 6, dtype=torch.float64)
    for index, param in enumerate(params):
        rows = torch.stack(
            [
                torch.zeros(param.numel(), dtype=torch.float32, device=param.device)
                if buffers[g][index] is None
                else buffers[g][index].reshape(-1).float()
                for g in range(6)
            ]
        )
        dots[index] = (rows.double() @ rows.double().T).cpu()
        param.grad = rows.sum(0).view_as(param).to(param.dtype)
    return dots


def install_worker() -> None:
    """Idempotent; replaces DataParallelPPOActor.update_policy in this process."""
    global _INSTALLED
    if _INSTALLED or not enabled():
        return
    import torch
    import torch.distributed as dist
    from verl.trainer.core_algos import compute_policy_loss
    from verl.utils.py_functional import append_to_dict
    from verl.workers.actor import dp_actor

    actor_class = dp_actor.DataParallelPPOActor
    original = actor_class.update_policy

    @functools.wraps(original)
    def update_policy(self, data):
        if "grad_group" not in data.batch.keys():
            return original(self, data)
        if (
            self.config.dynamic_batching
            or self.config.ppo_epochs != 1
            or self.config.use_kl_loss
        ):
            raise ValueError("grad conflict needs one-rollout micro-batches, no KL")
        self.actor_module.train()
        temperature = data.meta_info["temperature"]
        keys = ["input_ids", "attention_mask", "position_ids", "responses"]
        keys += ["response_mask", "old_log_probs", "advantages", "grad_group"]
        mini_batches = data.select(keys, ["multi_modal_inputs"]).split(
            self.config.global_batch_size_per_device
        )
        named = [
            (n, p) for n, p in self.actor_module.named_parameters() if p.requires_grad
        ]
        names, params = [n for n, _ in named], [p for _, p in named]
        metrics = defaultdict(list)
        for mini_batch in mini_batches:
            total_tokens = torch.sum(mini_batch.batch["response_mask"])
            dist.all_reduce(total_tokens, op=dist.ReduceOp.SUM)
            buffers = [[None] * len(params) for _ in range(6)]
            for micro in mini_batch.split(1):  # EasyR1's loss, one rollout at a time
                inputs = {**micro.batch, **micro.non_tensor_batch}
                log_probs = self._forward_micro_batch(inputs, temperature=temperature)
                pg_loss, pg_metrics = compute_policy_loss(
                    old_log_probs=inputs["old_log_probs"],
                    log_probs=log_probs,
                    advantages=inputs["advantages"],
                    response_mask=inputs["response_mask"],
                    clip_ratio_low=self.config.clip_ratio_low,
                    clip_ratio_high=self.config.clip_ratio_high,
                    clip_ratio_dual=self.config.clip_ratio_dual,
                    loss_avg_mode=self.config.loss_avg_mode,
                )
                tokens = torch.sum(inputs["response_mask"])
                (pg_loss * tokens * self.world_size / total_tokens).backward()
                take_grads(params, buffers, int(inputs["grad_group"][0]))
                append_to_dict(
                    metrics,
                    {
                        "actor/pg_loss": pg_loss.detach().item(),
                        "actor/pg_clipfrac_higher": pg_metrics["pg_clipfrac_higher"],
                        "actor/pg_clipfrac_lower": pg_metrics["pg_clipfrac_lower"],
                        "actor/entropy_loss": pg_metrics["entropy_loss"],
                        "actor/ppo_kl": pg_metrics["ppo_kl"],
                    },
                )
            dots = finish(params, buffers).to(torch.cuda.current_device())
            dist.all_reduce(dots, op=dist.ReduceOp.SUM)
            if self.rank == 0:
                print(
                    json.dumps({"grad_conflict": summary(names, dots.cpu())}),
                    flush=True,
                )
            grad_norm = self._optimizer_step()
            append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})
        return metrics

    actor_class.update_policy = update_policy
    _INSTALLED = True


def worker_class():
    """The actor worker for grad-conflict runs: installs install_worker() in
    each worker process, then delegates every RPC to one real FSDPWorker (the
    pattern of tricoder.training.sampling.worker_class)."""
    from verl.workers.fsdp_workers import FSDPWorker

    class GradConflictWorker(FSDPWorker.__bases__[0]):
        def __init__(self, *args, **kwargs):
            importlib.import_module("tricoder.training.gradconflict").install_worker()
            module = importlib.import_module("verl.workers.fsdp_workers")
            real = module.FSDPWorker(*args, **kwargs)
            self.__dict__.update(real.__dict__)
            self._grad_conflict_worker = real

    def delegate(name, method):
        @functools.wraps(method)
        def call(self, *args, **kwargs):
            worker = importlib.import_module("verl.workers.fsdp_workers").FSDPWorker
            return getattr(worker, name)(self._grad_conflict_worker, *args, **kwargs)

        return call

    for name in dir(FSDPWorker):
        method = getattr(FSDPWorker, name)
        if callable(method) and hasattr(method, "attrs_3141562937"):
            setattr(GradConflictWorker, name, delegate(name, method))
    return GradConflictWorker
