"""Lazy, pinned EasyR1 pilot instrumentation. Importing never loads GPU code.

Call install() in the actual Runner and use instrumented_worker_classes() there
before Ray serializes actor/reward classes. Evidence observes upstream calls;
it never substitutes a trainer, loss, gradient, renderer or checkpoint writer.
Only one actual update per invocation can produce an acceptance receipt;
explicit same-world native checkpoint continuation is separately labelled.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import inspect
import json
import math
import os
import re
import stat
import threading
from collections import Counter
from pathlib import Path

SOURCE_PINS: dict[str, str] = {
    "verl.workers.actor.dp_actor": "e795aba88eea9977569f4fcea07e8dd1431bdc45670f42e07a4375078e30fa7f",
    "verl.trainer.ray_trainer": "feea06204f92029efd7d87a6c3215bd2efb0d124f3c822d199153d263fe31993",
    "verl.workers.fsdp_workers": "4408a4a6c71a54b535216bd9a47b29c9d2785eb5289c0b68b2b5977322f900a5",
    "verl.utils.checkpoint.fsdp_checkpoint_manager": "8fed9058efeef85c8668535876b83428b8425f584304155bc79f78ebba40aec6",
    "verl.workers.reward.function": "2d003fb524d1c2f00709540fb507768b2eb3badf657a4ad201f46a7d1e25e75a",
}
MAX_JSON_BYTES: int = 1024**2
MAX_SAMPLES: int = 64  # eight prompts of eight responses
_INSTALLED: str | None = None
_ACTIVE: object | None = None
_STATE: dict = {}


def canonical(value: object) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def finite(value: object, label: str, positive: bool = False) -> float:
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or positive
        and value <= 0
    ):
        raise ValueError(
            label + " requires a finite" + (" positive" if positive else "") + " number"
        )
    return float(value)


def integer(value: object, label: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(label + " requires an integer, never bool")
    return value


def pin(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("explicit SHA256 required")
    return value


def group_size(binding: dict) -> int:
    """Responses per prompt: 16 in the coverage ablation."""
    return 16 if binding.get("coverage") else 8


def max_samples(binding: dict) -> int:
    return MAX_SAMPLES * group_size(binding) // 8


def response_observation(
    rows: list, lengths: list, uids: list, limit: int = MAX_SAMPLES
) -> dict:
    """Match upstream decoding's valid prefix, independent of padding width."""
    if (
        not 0 < len(rows) <= limit
        or len(lengths) != len(rows)
        or len(uids) != len(rows)
    ):
        raise ValueError("bounded response identities required")
    response_pins, uid_pins = [], []
    for row, length, uid in zip(rows, lengths, uids):
        integer(length, "response length", 1)
        if length > len(row) or any(
            type(token) is not int or token < 0 for token in row[:length]
        ):
            raise ValueError("valid response token prefix required")
        if not isinstance(uid, str) or not uid:
            raise ValueError("case UID required")
        response_pins.append(hashlib.sha256(canonical(row[:length])).hexdigest())
        uid_pins.append(hashlib.sha256(canonical(uid)).hexdigest())
    return {
        "response_lengths": lengths,
        "response_token_sha256": response_pins,
        "case_uid_sha256": uid_pins,
    }


def digest_file(path: Path) -> str:
    checksum = hashlib.sha256()
    before = path.stat()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            checksum.update(block)
    after = path.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError("checkpoint/source changed while hashing")
    return checksum.hexdigest()


def safe(path: Path, directory: bool = False) -> Path:
    path = path.absolute()
    if ".." in path.parts or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("evidence paths must not traverse ancestors/symlinks")
    mode = path.stat().st_mode
    if not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)):
        raise ValueError("regular evidence path required")
    return path.resolve(strict=True)


def bindings() -> dict:
    raw = os.environ.get("VINCICODER_VIRL_POSTPILOT_BINDINGS", "")
    if len(raw) > MAX_JSON_BYTES or os.environ.get("VINCICODER_VIRL_PILOT") != "1":
        raise ValueError("instrumentation requires an explicitly gated bounded pilot")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate pilot binding")
            result[key] = value
        return result

    value = json.loads(raw, object_pairs_hook=unique)
    required = {
        "recipe_sha256",
        "checkpoint_manifest_sha256",
        "conversion_receipt_sha256",
        "data_sha256",
        "format_prompt_sha256",
        "effective_config_sha256",
        "run_id",
        "runtime",
        "data_path",
        "image_dir",
        "actor_gpus_per_node",
        "nnodes",
        "tensor_parallel_size",
        "reward_gpus",
        "max_prompt_length",
        "max_response_length",
        "min_pixels",
        "max_pixels",
    }
    if not isinstance(value, dict) or not required <= set(value):
        raise ValueError("complete postpilot bindings required")
    for name in required:
        if name.endswith("sha256"):
            pin(value[name])
    if not re.fullmatch("[0-9a-f]{32}", value["run_id"]) or value["runtime"] not in {
        "local",
        "gpu4",
        "gpu2",
    }:
        raise ValueError("pilot run/runtime binding differs")
    for name in ("data_path", "image_dir"):
        if (
            not isinstance(value[name], str)
            or not Path(value[name]).is_absolute()
            or ".." in Path(value[name]).parts
        ):
            raise ValueError("pilot data/image paths must be absolute")
    for name in (
        "actor_gpus_per_node",
        "nnodes",
        "tensor_parallel_size",
        "reward_gpus",
        "max_prompt_length",
        "max_response_length",
        "min_pixels",
        "max_pixels",
    ):
        integer(value[name], name, 1)
    if value["reward_gpus"] != 1 or value["actor_gpus_per_node"] * value["nnodes"] > 16:
        raise ValueError("bounded topology differs")
    if "resume" in value:
        from tricoder.training.resume import validate_contract

        resume = validate_contract(value["resume"])
        if value["actor_gpus_per_node"] * value["nnodes"] != resume["world_size"]:
            raise ValueError("resume world size differs from actor topology")
        if any(
            value.get(name) != expected
            for name, expected in {
                **resume["previous_binding"],
                **resume["previous_topology"],
            }.items()
        ):
            raise ValueError("resume changed parent data/model/recipe/scorer identity")
    return value


def validate_rank_reports(reports: list[dict], binding: dict) -> dict:
    world = binding["actor_gpus_per_node"] * binding["nnodes"]
    if len(reports) != world or {r.get("rank") for r in reports} != set(range(world)):
        raise ValueError("missing or duplicate actor rank evidence")
    square, losses, rates = 0.0, [], []
    for report in reports:
        integer(report["rank"], "actor rank")
        if (
            report.get("binding_sha256")
            != hashlib.sha256(canonical(binding)).hexdigest()
        ):
            raise ValueError("stale/wrong rank binding")
        updates = report.get("updates", [])
        if len(updates) != 1:
            raise ValueError("exactly one policy optimizer update per rank required")
        update = updates[0]
        if (
            integer(update["optimizer_step"], "optimizer step", 1) != 1
            or update.get("update_skipped") is not False
        ):
            raise ValueError("repeated/skipped optimizer update")
        if finite(update["grad_norm"], "gradient norm") < 0:
            raise ValueError("negative gradient norm")
        if not update.get("losses") or not update.get("learning_rates"):
            raise ValueError("actual policy losses and learning rates required")
        losses.extend(finite(v, "policy loss") for v in update["losses"])
        rates.extend(finite(v, "learning rate", True) for v in update["learning_rates"])
        samples = update.get("local_samples", [])
        if not samples or len(samples) > 8:
            raise ValueError("bounded sampled local shards required")
        for sample in samples:
            integer(sample["sampled_elements"], "sample elements", 1)
            if sample["sampled_elements"] > 256:
                raise ValueError("sample exceeds bounded local-shard budget")
            integer(sample["changed_elements"], "changed elements")
            if sample["changed_elements"] > sample["sampled_elements"]:
                raise ValueError("invalid changed element count")
            delta = finite(sample["delta_l2_squared"], "sample delta")
            if delta < 0 or (delta > 0) != (sample["changed_elements"] > 0):
                raise ValueError("invalid/noop sampled delta")
            square += delta
    if square <= 0:
        raise ValueError("no measured parameter change; pilot cannot pass")
    return {
        "trainable_parameter_delta_l2": math.sqrt(square),
        "loss": sum(losses) / len(losses),
        "learning_rate": min(rates),
    }


def checkpoint_names(step: int, world: int) -> list[str]:
    """Every file one upstream EasyR1 actor checkpoint writes, across nodes."""
    prefix = f"global_step_{step}"
    names = [prefix + "/dataloader.pt", "checkpoint_tracker.json"]
    for rank in range(world):
        names.extend(
            f"{prefix}/actor/{kind}_world_size_{world}_rank_{rank}.pt"
            for kind in ("model", "optim", "extra_state")
        )
    names.extend(
        prefix + "/actor/huggingface/" + name
        for name in ("config.json", "generation_config.json")
    )
    return names


def checkpoint_files(
    output: Path,
    step: int,
    world: int,
    *,
    expected_step: int = 1,
    runner_node_only: bool = False,
) -> list[dict]:
    root = safe(output, True)
    if (
        expected_step not in (1, 2)
        or integer(step, "checkpoint global step", 1) != expected_step
    ):
        raise ValueError("explicit bounded one-update checkpoint step required")
    prefix = f"global_step_{step}"
    result = []
    for name in checkpoint_names(step, world):
        # Multi-node: actor shards and rank-0 HF files may live on other nodes;
        # the all-node publication proves those bytes. The Runner's own
        # tracker and dataloader state stay mandatory here.
        if runner_node_only and "/actor/" in name and not (root / name).exists():
            continue
        path = safe(root / name)
        if not path.is_relative_to(root) or path.stat().st_size == 0:
            raise ValueError("empty/outside checkpoint payload")
        result.append(
            {"path": name, "bytes": path.stat().st_size, "sha256": digest_file(path)}
        )
    tracker_path = safe(root / "checkpoint_tracker.json")
    if tracker_path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError("checkpoint tracker JSON exceeds bounded budget")
    tracker = json.loads(tracker_path.read_text())
    if (
        type(tracker.get("last_global_step")) is not int
        or tracker["last_global_step"] != step
        or tracker.get("last_actor_path") != str(root / prefix / "actor")
    ):
        raise ValueError("checkpoint tracker is stale/wrong")
    return result


def write_acceptance(
    output: Path,
    binding: dict,
    reports: list[dict],
    trajectory: dict,
    reward: dict,
    step: int,
    *,
    resume_driver: dict | None = None,
) -> dict:
    measured = validate_rank_reports(reports, binding)
    resume = binding.get("resume")
    if resume:
        from tricoder.training.resume import validate_restore_reports

        validate_restore_reports(reports, resume, resume_driver or {})
    if digest_file(safe(Path(binding["data_path"]))) != binding["data_sha256"]:
        raise ValueError("pilot data changed before acceptance")
    samples = integer(trajectory["samples"], "rollout samples", 1)
    groups = trajectory["group_sizes"]
    if (
        not groups
        or len(groups) > 8
        or any(type(n) is not int or n != group_size(binding) for n in groups)
        or sum(groups) != samples
        or samples > max_samples(binding)
    ):
        raise ValueError("actual GRPO groups must contain the bound responses each")
    lengths = trajectory.get("response_lengths", [])
    response_pins = trajectory.get("response_token_sha256", [])
    if (
        len(lengths) != samples
        or any(type(n) is not int or n <= 0 for n in lengths)
        or len(response_pins) != samples
    ):
        raise ValueError("actual response length/token pins required")
    for value in response_pins:
        pin(value)
    if reward.get("response_token_sha256") != response_pins:
        raise ValueError("scored response tokens differ from optimized trajectory")
    uid_pins = trajectory.get("case_uid_sha256", [])
    if (
        len(uid_pins) != samples
        or reward.get("case_uid_sha256") != uid_pins
        or reward.get("response_lengths") != lengths
    ):
        raise ValueError(
            "scored response identities/lengths differ from optimized trajectory"
        )
    for value in uid_pins:
        pin(value)
    # Stage-2 3D rollouts are scored on four views each (reward_3d).
    views = 4 if binding.get("stage2_supplement_receipt_sha256") else 1
    if (
        integer(reward["samples"], "reward samples", 1) != samples
        or integer(reward["render_successes"], "render successes", 1) > samples
        or integer(reward["dino_pairs"], "DINO pairs", 1) > samples * views
    ):
        raise ValueError("bounded actual render/DINO trajectory evidence required")
    values = [finite(v, "reward") for v in reward["overall"]]
    if any(not 0 <= v <= 1 for v in values):
        raise ValueError("ViRL rewards outside pinned scorer range")
    optimized = [finite(v, "optimized reward") for v in trajectory["rewards"]]
    if (
        len(values) != samples
        or len(optimized) != samples
        or any(
            not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-7)
            for a, b in zip(values, optimized)
        )
    ):
        raise ValueError("reward output does not match optimized trajectory")
    multinode = binding["nnodes"] > 1
    files = checkpoint_files(
        output,
        step,
        binding["actor_gpus_per_node"] * binding["nnodes"],
        expected_step=2 if resume else 1,
        runner_node_only=multinode,
    )
    receipt = {
        **binding,
        **measured,
        "schema_version": 1,
        "kind": "virl_grpo_update",
        "status": "passed",
        "algorithm": "grpo",
        "real_data": True,
        "optimizer_steps": 1,
        "loss_finite": True,
        "gradients_finite": True,
        "update_skipped": False,
        "delta_measurement": "sampled_local_shards_l2_not_full_model_norm",
        "training_reproduction_verified": False,
        "rank_reports": reports,
        "trajectory": trajectory,
        "reward_observation": reward,
        "checkpoint_files": files,
        "checkpoint_files_scope": "runner_node" if multinode else "complete",
        "checkpoint": str(safe(output, True) / f"global_step_{step}"),
    }
    if resume:
        receipt.update(
            stage="native_checkpoint_restore_and_one_new_update",
            resumed_from_global_step=1,
            global_step=2,
            native_restore_resume_verified=True,
            resume_driver=resume_driver,
            uninterrupted_continuation_parity_verified=False,
        )
    if len(canonical(receipt)) > MAX_JSON_BYTES:
        raise ValueError("acceptance receipt exceeds bounded evidence budget")
    path = output / "virl_pilot_acceptance.json"
    with path.open("xb") as sink:
        sink.write(canonical(receipt))
    return receipt


def install() -> None:
    """Runtime-only installation, repeated calls are idempotent for one binding."""
    global _INSTALLED
    binding = bindings()
    binding_sha = hashlib.sha256(canonical(binding)).hexdigest()
    if _INSTALLED is not None:
        if _INSTALLED != binding_sha:
            raise ValueError("instrumentation cannot change pilot bindings")
        return
    if digest_file(safe(Path(binding["data_path"]))) != binding["data_sha256"]:
        raise ValueError("pilot input data SHA differs")
    safe(Path(binding["image_dir"]), True)
    output = Path(os.environ.get("VINCICODER_VIRL_OUTPUT_DIR", ""))
    if not output.is_absolute() or ".." in output.parts:
        raise ValueError("invocation-owned absolute pilot output required")
    modules = {name: importlib.import_module(name) for name in SOURCE_PINS}
    for name, module in modules.items():
        if digest_file(safe(Path(module.__file__))) != SOURCE_PINS[name]:
            raise ValueError("pinned EasyR1 instrumentation source differs: " + name)
    import numpy as np
    import torch

    actor_module = modules["verl.workers.actor.dp_actor"]
    trainer_module = modules["verl.trainer.ray_trainer"]
    worker_module = modules["verl.workers.fsdp_workers"]
    reward_module = modules["verl.workers.reward.function"]
    actor = actor_module.DataParallelPPOActor
    originals = {
        "update": actor.update_policy,
        "step": actor._optimizer_step,
        "loss": actor_module.compute_policy_loss,
        "worker_update": worker_module.FSDPWorker.update_actor,
        "advantage": trainer_module.compute_advantage,
        "reduce": trainer_module.reduce_metrics,
        "init_workers": trainer_module.RayPPOTrainer.init_workers,
        "save": trainer_module.RayPPOTrainer._save_checkpoint,
        "reward": reward_module.BatchFunctionRewardManager.compute_reward,
    }
    expected = {
        "update": ("self", "data"),
        "step": ("self",),
        "worker_update": ("self", "data"),
        "save": ("self",),
    }
    for name, parameters in expected.items():
        if tuple(inspect.signature(originals[name]).parameters) != parameters:
            raise ValueError("pinned instrumentation API differs: " + name)
    if binding.get("resume"):
        from tricoder.training.resume import install_native_observers

        install_native_observers(
            binding["resume"],
            modules["verl.utils.checkpoint.fsdp_checkpoint_manager"],
            trainer_module.RayPPOTrainer,
            _STATE,
        )

    @functools.wraps(originals["loss"])
    def policy_loss(*args, **kwargs):
        result = originals["loss"](*args, **kwargs)
        if _ACTIVE is not None:
            if len(_ACTIVE._virl_losses) >= max_samples(binding):
                raise ValueError("policy loss observation exceeds bounded pilot")
            _ACTIVE._virl_losses.append(
                finite(result[0].detach().item(), "policy loss")
            )
        return result

    @functools.wraps(originals["step"])
    def optimizer_step(self):
        if getattr(self, "_virl_updates", None):
            raise ValueError("pilot attempted repeated optimizer update")
        rates = [
            finite(g["lr"], "learning rate", True)
            for g in self.actor_optimizer.param_groups
        ]
        sampled = []
        candidates = [
            (name, parameter)
            for name, parameter in self.actor_module.named_parameters()
            if parameter.requires_grad and parameter.numel()
        ]
        selected = (
            sorted({round(i * (len(candidates) - 1) / 7) for i in range(8)})
            if candidates
            else []
        )
        for index in selected:
            name, parameter = candidates[index]
            view = parameter.detach().view(-1)
            before = view[:256].to(device="cpu", dtype=torch.float64).clone()
            if not torch.isfinite(before).all().item():
                raise ValueError("nonfinite parameter sample")
            sampled.append((name, parameter, before))
        if not sampled or not self._virl_losses:
            raise ValueError("no actual sampled policy loss/shards")
        grad_norm = originals["step"](self)
        finite(grad_norm.detach().item(), "gradient norm")
        observations = []
        for name, parameter, before in sampled:
            after = (
                parameter.detach()
                .view(-1)[: len(before)]
                .to(device="cpu", dtype=torch.float64)
            )
            delta = after - before
            observations.append(
                {
                    "name": name,
                    "sampled_elements": len(before),
                    "changed_elements": int(torch.count_nonzero(delta).item()),
                    "delta_l2_squared": finite(
                        torch.sum(delta * delta).item(), "sample delta"
                    ),
                }
            )
        self._virl_updates = [
            {
                "optimizer_step": 1,
                "learning_rates": rates,
                "grad_norm": grad_norm.detach().item(),
                "losses": self._virl_losses[:],
                "local_samples": observations,
                "update_skipped": False,
            }
        ]
        return grad_norm

    @functools.wraps(originals["update"])
    def update_policy(self, data):
        global _ACTIVE
        if (
            _ACTIVE is not None
            or getattr(self, "_virl_updates", None)
            or self.config.ppo_epochs != 1
            or self.config.use_kl_loss
        ):
            raise ValueError("fresh one-update no-KL actor required")
        self._virl_losses = []
        _ACTIVE = self
        try:
            return originals["update"](self, data)
        finally:
            _ACTIVE = None

    @functools.wraps(originals["worker_update"])
    def worker_update(self, data):
        result = originals["worker_update"](self, data)
        if result.batch is not None:
            raise ValueError("pinned actor metric result must have batch=None")
        report = {
            "rank": self.rank,
            "binding_sha256": binding_sha,
            "updates": self.actor._virl_updates,
        }
        if binding.get("resume"):
            report["resume"] = _STATE.get("resume_rank", {})
        result.non_tensor_batch["_virl_rank_evidence"] = np.array(
            [canonical(report).decode()], dtype=object
        )
        result.check_consistency()
        return result

    @functools.wraps(originals["advantage"])
    def advantage(data, adv_estimator, gamma=1.0, lam=1.0):
        if str(adv_estimator) != "grpo" or _STATE.get("trajectory"):
            raise ValueError("one real GRPO batch required")
        result = originals["advantage"](data, adv_estimator, gamma, lam)
        groups = Counter(str(uid) for uid in data.non_tensor_batch["uid"])
        mask = data.batch["response_mask"]
        lengths = mask.sum(-1).detach().cpu().tolist()
        if (
            not lengths
            or len(lengths) > max_samples(binding)
            or any(n <= 0 for n in lengths)
        ):
            raise ValueError("nonempty bounded rollout responses required")
        rewards = data.batch["token_level_scores"].sum(-1).detach().cpu().tolist()
        for value in rewards:
            finite(value, "trajectory reward")
        _STATE["trajectory"] = {
            "samples": len(lengths),
            "group_sizes": sorted(groups.values()),
            "rewards": rewards,
            **response_observation(
                data.batch["responses"].detach().cpu().tolist(),
                lengths,
                [str(uid) for uid in data.non_tensor_batch["uid"]],
                max_samples(binding),
            ),
        }
        return result

    @functools.wraps(originals["init_workers"])
    def init_workers(self):
        resume = binding.get("resume")
        expected_load = (
            str(Path(resume["checkpoint_root"]) / "global_step_1") if resume else None
        )
        if (
            self.config.algorithm.adv_estimator != "grpo"
            or self.config.algorithm.disable_kl is not True
            or self.config.algorithm.use_kl_loss is not False
            or self.config.worker.rollout.n != group_size(binding)
            or self.config.trainer.max_steps != (2 if resume else 1)
            or self.config.trainer.find_last_checkpoint
            or (
                self.config.trainer.load_checkpoint_path != expected_load
                if resume
                else bool(self.config.trainer.load_checkpoint_path)
            )
        ):
            raise ValueError("recorder requires fresh one-step GRPO pilot of bound n")
        if (
            Path(self.config.trainer.save_checkpoint_path).absolute() != output
            or self.config.worker.actor.optim.lr != 1e-6
        ):
            raise ValueError("pilot output or locked optimizer LR differs")
        originals["init_workers"](self)
        original_update = self.actor_rollout_ref_wg.update_actor

        def collect(data):
            result = original_update(data)
            raw = result.non_tensor_batch.pop("_virl_rank_evidence", None)
            if raw is None:
                raise ValueError(
                    "missing actual actor instrumentation; returned metric keys: "
                    + ",".join(sorted(result.non_tensor_batch))
                )
            if _STATE.get("reports"):
                raise ValueError("repeated actual actor instrumentation")
            reports = [json.loads(str(item)) for item in raw]
            validate_rank_reports(reports, binding)
            _STATE["reports"] = reports
            return result

        self.actor_rollout_ref_wg.update_actor = collect

    @functools.wraps(originals["reduce"])
    def reduce_metrics(metrics):
        observed = metrics.pop("_virl_reward_evidence", None)
        if observed is not None:
            if _STATE.get("reward") or len(observed) != 1:
                raise ValueError("repeated/nonbounded reward evidence")
            _STATE["reward"] = json.loads(observed[0])
        return originals["reduce"](metrics)

    @functools.wraps(originals["reward"])
    def reward(self, data):
        original_fn = self.reward_fn
        if len(data) > max_samples(binding):
            raise ValueError("reward trajectory exceeds bounded pilot")
        observed = {
            "samples": len(data),
            "render_successes": 0,
            "dino_pairs": 0,
            "overall": [],
            **response_observation(
                data.batch["responses"].detach().cpu().tolist(),
                data.batch["response_mask"].sum(-1).detach().cpu().tolist(),
                [str(uid) for uid in data.non_tensor_batch["uid"]],
                max_samples(binding),
            ),
        }

        def observe(inputs):
            function = (
                original_fn.func
                if isinstance(original_fn, functools.partial)
                else original_fn
            )
            namespace = function.__globals__
            runtime = namespace.get("_runtime")
            if runtime is None:
                raise ValueError("actual ViRL render/DINO reward runtime hook missing")

            def instrument(settings):
                scorer, renderer = runtime(settings)
                lock = threading.Lock()  # renders run on concurrent threads

                def render(language, code):
                    image = renderer(language, code)
                    if image is not None:
                        with lock:
                            observed["render_successes"] += 1
                    return image

                def score(original, generated):
                    values = scorer(original, generated)
                    observed["dino_pairs"] += len(original)
                    return values

                return score, render

            namespace["_runtime"] = instrument
            try:
                scores = original_fn(inputs)
            finally:
                namespace["_runtime"] = runtime
            observed["overall"] = [
                finite(score["overall"], "reward") for score in scores
            ]
            return scores

        self.reward_fn = observe
        try:
            result, metrics = originals["reward"](self, data)
        finally:
            self.reward_fn = original_fn
        metrics["_virl_reward_evidence"] = [canonical(observed).decode()]
        return result, metrics

    @functools.wraps(originals["save"])
    def save_checkpoint(self):
        originals["save"](self)
        if (
            self.global_step != (2 if binding.get("resume") else 1)
            or self.config.trainer.save_model_only
        ):
            raise ValueError("complete one-step model/optimizer checkpoint required")
        write_acceptance(
            Path(self.config.trainer.save_checkpoint_path),
            binding,
            _STATE.get("reports", []),
            _STATE.get("trajectory", {}),
            _STATE.get("reward", {}),
            self.global_step,
            resume_driver=_STATE.get("resume_driver"),
        )

    actor_module.compute_policy_loss = policy_loss
    actor._optimizer_step, actor.update_policy = optimizer_step, update_policy
    worker_module.FSDPWorker.update_actor = worker_update
    trainer_module.compute_advantage, trainer_module.reduce_metrics = (
        advantage,
        reduce_metrics,
    )
    trainer_module.RayPPOTrainer.init_workers = init_workers
    trainer_module.RayPPOTrainer._save_checkpoint = save_checkpoint
    reward_module.BatchFunctionRewardManager.compute_reward = reward
    _INSTALLED = binding_sha


def instrumented_worker_classes():
    """Select these in actual Runner before ray.remote serializes either class."""
    install()
    from verl.workers.fsdp_workers import FSDPWorker
    from verl.workers.reward.function import BatchFunctionRewardManager

    # EasyR1 create_colocated_worker_cls uses the immediate base as its outer
    # container. Subclassing FSDPWorker directly breaks its no-argument init.
    # Preserve Worker as the base and delegate RPCs to exactly one real worker.
    class EvidenceFSDPWorker(FSDPWorker.__bases__[0]):
        def __init__(self, *args, **kwargs):
            install()
            # Stage 2's per-task rollout sampling (no-op unless enabled).
            importlib.import_module("tricoder.training.sampling").install()
            # Never instantiate the class alias captured by the driver. Ray
            # serializes the local class and its closures before worker-side
            # installation; only the importing process owns the patched class.
            worker = importlib.import_module("verl.workers.fsdp_workers").FSDPWorker
            real_worker = worker(*args, **kwargs)
            self.__dict__.update(real_worker.__dict__)
            self._virl_worker = real_worker

    def delegate(name, method):
        @functools.wraps(method)
        def call(self, *args, **kwargs):
            # Resolve RPCs on the worker-process module, not a serialized
            # method/class snapshot that can bypass installed instrumentation.
            worker = importlib.import_module("verl.workers.fsdp_workers").FSDPWorker
            return getattr(worker, name)(self._virl_worker, *args, **kwargs)

        return call

    for name in dir(FSDPWorker):
        method = getattr(FSDPWorker, name)
        if callable(method) and hasattr(method, "attrs_3141562937"):
            setattr(EvidenceFSDPWorker, name, delegate(name, method))

    class EvidenceRewardManager(BatchFunctionRewardManager):
        def __init__(self, *args, **kwargs):
            install()
            super().__init__(*args, **kwargs)

        def compute_reward(self, data):
            # Ray may inspect/cache inherited methods before actor construction.
            # Resolve the patched base at invocation, not serialized lookup time.
            install()
            reward = importlib.import_module(
                "verl.workers.reward.function"
            ).BatchFunctionRewardManager
            return reward.compute_reward(self, data)

    # Local qualnames intentionally force cloudpickle's by-value class path;
    # neither class is exported under an upstream importable class name.
    EvidenceFSDPWorker.__module__ = __name__
    EvidenceRewardManager.__module__ = __name__
    return EvidenceFSDPWorker, EvidenceRewardManager
