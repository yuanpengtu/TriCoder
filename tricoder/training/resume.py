"""Explicit, hash-bound native EasyR1 restore observers; no alternate loader.

Import is tensor-free. The bounded mode restores global step1 and performs
one new optimizer update at step2. It does not claim rollout/driver RNG parity.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import re
from pathlib import Path

BASE = "store://tricoder/"
CONTINUATION_FIELDS = (
    "recipe_sha256",
    "checkpoint_manifest_sha256",
    "data_sha256",
    "format_prompt_sha256",
    "sandbox_runtime_sha256",
)


def canonical(value):
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def digest(path):
    path = regular(path)
    before = path.stat()
    checksum = hashlib.sha256()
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
        raise ValueError("resume payload changed during verification")
    return checksum.hexdigest()


def regular(path, directory=False):
    path = Path(path).absolute()
    if ".." in path.parts or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("resume path traversal/symlink forbidden")
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError("missing regular resume payload")
    return path.resolve(strict=True)


def pin(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("external SHA256 required")
    return value


def read_pinned(path, expected):
    if digest(path) != pin(expected) or Path(path).stat().st_size > 1024**2:
        raise ValueError("resume manifest SHA/size differs")

    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("duplicate resume manifest key")
            value[key] = item
        return value

    value = json.loads(Path(path).read_text(), object_pairs_hook=unique)
    if not isinstance(value, dict):
        raise ValueError("resume manifest object required")
    return value


def checkpoint_names(world, step):
    if (
        type(world) is not int
        or world not in (1, 2)
        or type(step) is not int
        or step not in (1, 2)
    ):
        raise ValueError("bounded checkpoint step/world differs")
    prefix = f"global_step_{step}"
    return [
        f"{prefix}/dataloader.pt",
        "checkpoint_tracker.json",
        *[
            f"{prefix}/actor/{kind}_world_size_{world}_rank_{rank}.pt"
            for rank in range(world)
            for kind in ("model", "optim", "extra_state")
        ],
        *[
            f"{prefix}/actor/huggingface/{name}"
            for name in ("config.json", "generation_config.json")
        ],
    ]


def validate_contract(value):
    if (
        value.get("schema_version") != 1
        or value.get("kind") != "native_grpo_resume_contract"
        or type(value.get("from_global_step")) is not int
        or value["from_global_step"] != 1
        or type(value.get("to_global_step")) is not int
        or value["to_global_step"] != 2
        or type(value.get("world_size")) is not int
        or value["world_size"] != 2
    ):
        raise ValueError("only explicit same-world step1-to-step2 resume is accepted")
    uri = value.get("checkpoint_uri")
    if (
        not isinstance(uri, str)
        or not uri.startswith(BASE)
        or uri.endswith("/")
        or not re.fullmatch(r"[A-Za-z0-9_/-]+", uri[len(BASE) :])
        or ".." in uri.split("/")
        or "//" in uri[len(BASE) :]
    ):
        raise ValueError("resume checkpoint outside exact authorized object scope")
    files = value.get("files", [])
    names = checkpoint_names(value["world_size"], 1)
    if len(files) != len(names) or {e.get("path") for e in files} != set(names):
        raise ValueError("complete unique native checkpoint inventory required")
    for entry in files:
        pin(entry.get("sha256"))
        if type(entry.get("bytes")) is not int or entry["bytes"] <= 0:
            raise ValueError("positive checkpoint bytes required")
    pin(value.get("publication_sha256"))
    pin(value.get("previous_receipt_sha256"))
    previous = value.get("previous_binding", {})
    if set(previous) != set(CONTINUATION_FIELDS):
        raise ValueError("parent data/model/recipe/scorer binding required")
    for expected in previous.values():
        pin(expected)
    topology = {
        "runtime": "gpu4",
        "actor_gpus_per_node": 2,
        "nnodes": 1,
        "tensor_parallel_size": 2,
    }
    if value.get("previous_topology") != topology:
        raise ValueError("native parent runtime/actor/rollout topology differs")
    if any(
        type(value["previous_topology"][name]) is not int
        for name in topology
        if name != "runtime"
    ):
        raise ValueError("native topology integer fields never accept bool")
    return value


def load_publication(path, expected_sha, receipt_path, receipt_sha):
    publication = read_pinned(path, expected_sha)
    receipt = read_pinned(receipt_path, receipt_sha)
    if (
        publication.get("schema_version") != 1
        or publication.get("status") != "passed"
        or publication.get("full_round_trip_verified") is not True
        or publication.get("actual_grpo_receipt_sha256") != receipt_sha
        or publication.get("files") != receipt.get("checkpoint_files")
        or receipt.get("kind") != "virl_grpo_update"
        or receipt.get("status") != "passed"
        or receipt.get("algorithm") != "grpo"
        or receipt.get("real_data") is not True
        or type(receipt.get("optimizer_steps")) is not int
        or receipt["optimizer_steps"] != 1
        or receipt.get("loss_finite") is not True
        or receipt.get("gradients_finite") is not True
        or receipt.get("update_skipped") is not False
        or type(receipt.get("actor_gpus_per_node")) is not int
        or receipt["actor_gpus_per_node"] != 2
        or type(receipt.get("nnodes")) is not int
        or receipt["nnodes"] != 1
    ):
        raise ValueError("published actual GRPO checkpoint/receipt join differs")
    for name in ("learning_rate", "trainable_parameter_delta_l2"):
        number = receipt.get(name)
        if type(number) not in (int, float) or not math.isfinite(number) or number <= 0:
            raise ValueError("parent actual positive-LR update required")
    return validate_contract(
        {
            "schema_version": 1,
            "kind": "native_grpo_resume_contract",
            "from_global_step": 1,
            "to_global_step": 2,
            "world_size": 2,
            "checkpoint_uri": publication["checkpoint_uri"],
            "publication_sha256": expected_sha,
            "previous_receipt_sha256": receipt_sha,
            "files": publication["files"],
            "previous_binding": {name: receipt[name] for name in CONTINUATION_FIELDS},
            "previous_topology": {
                name: receipt.get(name)
                for name in (
                    "runtime",
                    "actor_gpus_per_node",
                    "nnodes",
                    "tensor_parallel_size",
                )
            },
        }
    )


def verify_staged(contract):
    validate_contract(contract)
    root = regular(contract["checkpoint_root"], True)
    for entry in contract["files"]:
        path = regular(root / entry["path"])
        if (
            not path.is_relative_to(root)
            or path.stat().st_size != entry["bytes"]
            or digest(path) != entry["sha256"]
        ):
            raise ValueError("staged native checkpoint SHA/bytes differs")
    return root / "global_step_1"


def state_digest(value):
    """Hash complete local tensor state and structure, not serialized ZIP bytes."""
    import numpy as np
    import torch

    checksum = hashlib.sha256()

    def mark(item):
        raw = canonical(item)
        checksum.update(len(raw).to_bytes(8, "big"))
        checksum.update(raw)

    def visit(item):
        # Check sharded tensors before torch.Tensor; they deliberately prohibit
        # ordinary detach/byte views. Hash every local shard plus its identity.
        if hasattr(item, "local_shards") and callable(item.local_shards):
            mark(["sharded", list(item.size())])
            for shard in sorted(
                item.local_shards(), key=lambda s: s.metadata.shard_offsets
            ):
                mark(
                    [
                        shard.metadata.shard_offsets,
                        shard.metadata.shard_sizes,
                        str(shard.metadata.placement),
                    ]
                )
                visit(shard.tensor)
        elif hasattr(item, "to_local") and hasattr(item, "placements"):
            mark(["dtensor", list(item.shape), [str(p) for p in item.placements]])
            visit(item.to_local())
        elif isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            mark(["tensor", str(tensor.dtype), list(tensor.shape)])
            raw = memoryview(tensor.reshape(-1).view(torch.uint8).numpy()).cast("B")
            for offset in range(0, len(raw), 8 * 1024**2):
                checksum.update(raw[offset : offset + 8 * 1024**2])
        elif isinstance(item, np.ndarray):
            if item.dtype.hasobject:
                raise ValueError("object ndarray cannot witness exact restored state")
            mark(["numpy", str(item.dtype), list(item.shape)])
            checksum.update(memoryview(np.ascontiguousarray(item)).cast("B"))
        elif isinstance(item, dict):
            mark(["dict", len(item)])
            for key in sorted(item, key=lambda k: (type(k).__name__, repr(k))):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            mark([type(item).__name__, len(item)])
            for child in item:
                visit(child)
        elif item is None or type(item) in (bool, str, int, float):
            if type(item) is float and not math.isfinite(item):
                raise ValueError("nonfinite restored scalar state")
            mark([type(item).__name__, item])
        elif isinstance(item, np.generic):
            mark(["numpy_scalar", str(item.dtype)])
            checksum.update(item.tobytes())
        else:
            raise ValueError("unsupported restored state type: " + type(item).__name__)

    visit(value)
    return checksum.hexdigest()


def install_native_observers(contract, checkpoint_module, trainer_class, state):
    """Observe actual pinned load/set-state APIs; never emulate loading."""
    validate_contract(contract)
    import torch
    from torch.distributed.checkpoint.state_dict import get_state_dict

    manager_class = checkpoint_module.FSDPCheckpointManager
    original_load = manager_class.load_checkpoint
    original_set = checkpoint_module.set_state_dict
    original_driver_load = trainer_class._load_checkpoint
    loading = {}

    @functools.wraps(original_set)
    def set_state(*args, **kwargs):
        if not loading:
            return original_set(*args, **kwargs)
        if loading.get("set_seen"):
            raise ValueError("repeated native set_state_dict during restore")
        loading["set_seen"] = True
        expected = {
            name: state_digest(kwargs[name])
            for name in ("model_state_dict", "optim_state_dict")
        }
        result = original_set(*args, **kwargs)
        model = kwargs.get("model", args[0] if args else None)
        optimizers = kwargs.get("optimizers", args[1] if len(args) > 1 else None)
        actual_model, actual_optimizer = get_state_dict(
            model, optimizers, options=kwargs["options"]
        )
        actual = {
            "model_state_dict": state_digest(actual_model),
            "optim_state_dict": state_digest(actual_optimizer),
        }
        if actual != expected:
            raise ValueError("native restored full local model/optimizer state differs")
        loading["states"] = {"expected": expected, "actual": actual}
        return result

    @functools.wraps(original_load)
    def load(self, path):
        if loading or state.get("resume_rank"):
            raise ValueError("repeated native checkpoint restore")
        expected_path = Path(contract["checkpoint_root"]) / "global_step_1/actor"
        if (
            regular(path, True) != regular(expected_path, True)
            or self.world_size != contract["world_size"]
            or not 0 <= self.rank < self.world_size
        ):
            raise ValueError("native checkpoint actor path/world/rank differs")
        index = {entry["path"]: entry for entry in contract["files"]}
        for kind in ("model", "optim", "extra_state"):
            name = f"global_step_1/actor/{kind}_world_size_{self.world_size}_rank_{self.rank}.pt"
            file = regular(Path(contract["checkpoint_root"]) / name)
            if (
                file.stat().st_size != index[name]["bytes"]
                or digest(file) != index[name]["sha256"]
            ):
                raise ValueError("native rank restore file SHA/bytes differs")
        extra = torch.load(
            expected_path
            / f"extra_state_world_size_{self.world_size}_rank_{self.rank}.pt",
            map_location="cpu",
            weights_only=False,
        )
        if set(extra) != {"lr_scheduler", "rng"} or set(extra["rng"]) != {
            "cpu",
            "cuda",
            "numpy",
            "random",
        }:
            raise ValueError("complete native scheduler/actor RNG state required")
        expected_extra = {name: state_digest(extra[name]) for name in extra}
        loading["rank"] = self.rank
        try:
            result = original_load(self, path)
            actual_extra = {
                "lr_scheduler": state_digest(self.lr_scheduler.state_dict()),
                "rng": state_digest(self.get_rng_state()),
            }
            if actual_extra != expected_extra or not loading.get("states"):
                raise ValueError(
                    "native scheduler/RNG restore differs or model/optimizer load unobserved"
                )
            state["resume_rank"] = {
                "rank": self.rank,
                "publication_sha256": contract["publication_sha256"],
                "native_load_verified": True,
                "full_local_state_verified": True,
                "state_fingerprints": loading["states"],
                "extra_state_fingerprints": {
                    "expected": expected_extra,
                    "actual": actual_extra,
                },
                "actor_rng_verified": True,
                "rollout_driver_rng_verified": False,
            }
            return result
        finally:
            loading.clear()

    @functools.wraps(original_driver_load)
    def driver_load(self):
        if state.get("resume_driver"):
            raise ValueError("repeated native dataloader restore")
        path = regular(
            Path(contract["checkpoint_root"]) / "global_step_1/dataloader.pt"
        )
        entry = next(
            e for e in contract["files"] if e["path"] == "global_step_1/dataloader.pt"
        )
        if digest(path) != entry["sha256"]:
            raise ValueError("native dataloader state SHA differs")
        expected = state_digest(
            torch.load(path, map_location="cpu", weights_only=False)
        )
        result = original_driver_load(self)
        actual = state_digest(self.train_dataloader.state_dict())
        if self.global_step != 1 or expected != actual:
            raise ValueError("native global step/dataloader cursor restore differs")
        state["resume_driver"] = {
            "global_step": 1,
            "expected_sha256": expected,
            "actual_sha256": actual,
            "dataloader_verified": True,
        }
        return result

    checkpoint_module.set_state_dict = set_state
    manager_class.load_checkpoint = load
    trainer_class._load_checkpoint = driver_load


def validate_restore_reports(reports, contract, driver):
    validate_contract(contract)
    if len(reports) != contract["world_size"] or {
        r.get("rank") for r in reports
    } != set(range(contract["world_size"])):
        raise ValueError("every restored actor rank required")
    for report in reports:
        proof = report.get("resume", {})
        if (
            proof.get("rank") != report["rank"]
            or proof.get("publication_sha256") != contract["publication_sha256"]
            or any(
                proof.get(key) is not True
                for key in (
                    "native_load_verified",
                    "full_local_state_verified",
                    "actor_rng_verified",
                )
            )
            or proof.get("rollout_driver_rng_verified") is not False
        ):
            raise ValueError("missing/stale native state restore proof")
        for name, keys in (
            ("state_fingerprints", {"model_state_dict", "optim_state_dict"}),
            ("extra_state_fingerprints", {"lr_scheduler", "rng"}),
        ):
            fingerprints = proof.get(name, {})
            if set(fingerprints.get("expected", {})) != keys or fingerprints[
                "expected"
            ] != fingerprints.get("actual"):
                raise ValueError(
                    "restored tensor/optimizer/scheduler/RNG state differs"
                )
            for value in fingerprints["expected"].values():
                pin(value)
    if (
        driver.get("global_step") != 1
        or driver.get("dataloader_verified") is not True
        or pin(driver.get("expected_sha256")) != driver.get("actual_sha256")
    ):
        raise ValueError("actual native dataloader cursor restore required")
