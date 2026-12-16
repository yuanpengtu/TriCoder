"""Gate and launch the pinned EasyR1 trainer; default operation only previews.

Required JSON manifests (all referenced files carry SHA-256 hashes):
* checkpoint: schema_version=1, kind=original_sft|published_vincicoder_pilot,
  checkpoint, model_id, model_revision, parameter_count, files=[{path, sha256}].
  Original SFT additionally supplies training_receipt={path, sha256}.
* gates: schema_version=1, source_revision, conversion_receipt_sha256,
  checkpoint_manifest_sha256, source_policy_sha256, recipe_sha256,
  gates={name: {status: passed|pending, evidence: [{path, sha256}]}}.
  Each passing evidence document binds recipe, checkpoint and conversion hashes.
  Token evidence additionally binds image_dir, data_path, data_sha256 (pilot) or
  the conversion hash (full corpus), formatting hash, the
  token/pixel limits, complete=true, failures=0, overlong_prompts=0,
  and an explicit nonnegative overlong_targets count. Nonzero reference-target
  counts additionally specify target_length_limit; they are reported, not filtered
  (reference answers are not GRPO policy inputs). Production model evidence must be kind=virl_grpo_update
  with real_data=true, finite loss/gradients, positive learning_rate and delta.
  Pilot model preflight may instead reference the original SFT training receipt
  (finite loss, positive LR, nonzero sampled update on this checkpoint), or
  kind=model_forward_compatibility evidence bound to the target runtime. Original
  SFT receipts are checked even when forward evidence is supplied.
* pilot: gates.pilot={authorized: true, real_data: true, max_steps: 1,
  data_path, data_sha256, rows: 1..8, source_revision, image_dir}.
  Pilot rows are compared exactly to converter output, including image hashes.
* post-pilot: output/virl_pilot_acceptance.json is a separately measured
  kind=virl_grpo_update receipt. It must bind the plan's postpilot_bindings and
  report exactly one optimizer update. No receipt is fabricated by this launcher;
  absent proof after a successful process exit leaves acceptance pending (exit 2).

Full reproduction requires every full gate. Pilots require the three pilot
gates plus scorer parity; pending full gates stay visible in the preview.
The caller supplies reviewed audit/acceptance evidence; this entrypoint does
not rerun the parent's full corpus audit, SFT job, or reward acceptance job.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import platform
import re
import subprocess
import sys
import types
from dataclasses import field, fields, make_dataclass
from pathlib import Path
from uuid import uuid4

# Repository root (the directory holding tricoder/, configs/ and third_party/).
ROOT = Path(__file__).resolve().parents[2]
RL_REVISION = "ec765248607068f213e29c6f81a640c278ae7dd7"
BASE_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
PUBLISHED_REVISION = "c27f6b81713e7d7166a41449fded06910a441d16"
PUBLISHED_SFT_REVISION = "589af3a310e4f24b1df736d8263e90dceea4bb5a"
RESEARCH_EXPORT = "tricoder_sft32_research_export"
# A 3DCode SFT export (C-lora) as a research RL start, trained from the published SFT.
TRAINED_EXPORT = "tricoder_3dcode_trained_export"
# Released weights a run may start from, by checkpoint kind. The SFT start is a
# stage-isolated ViRL experiment, never the faithful original-base chain.
PUBLISHED_SOURCES = {
    "published_vincicoder_pilot": (
        "hf://models/DocTron-Hub/VinciCoder-8B",
        PUBLISHED_REVISION,
    ),
    "published_vincicoder_sft": (
        "hf://models/DocTron-Hub/VinciCoder-8B-SFT",
        PUBLISHED_SFT_REVISION,
    ),
}
DINO_REVISION = "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c"
RL_ROWS = 42835
FULL_GATES = (
    "frozen_manifest",
    "token_inventory",
    "overlap_protocol",
    "scorer_parity",
    "validation_baseline",
    "model_compatibility",
    "gpu2_feasibility",
)
PILOT_GATES = (
    "pilot_token_inventory",
    "pilot_overlap_protocol",
    "pilot_model_compatibility",
    "scorer_parity",
)


def _native_research_unavailable() -> None:
    """The separate native research trainer is not part of this release."""
    raise NotImplementedError(
        "native research trainer (--native-* options) is not included in this "
        "release; run without --native-config"
    )


def _native_export_unavailable() -> None:
    """The native (DCP) SFT export chain is not part of this release."""
    raise NotImplementedError(
        "native SFT checkpoint export/validation is not included in this release; "
        "start RL from an HF-format checkpoint (published or tricoder_3dcode_trained_export)"
    )


class GateError(ValueError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def local_path(raw, *, directory=False) -> Path:
    if not raw or not Path(raw).is_absolute():
        raise GateError(
            "all asset and manifest paths must be explicit absolute local paths"
        )
    path = Path(raw).resolve(strict=True)
    if not (path.is_dir() if directory else path.is_file()):
        raise GateError(f"missing local {'directory' if directory else 'file'}: {raw}")
    return path


def document(path: Path) -> dict:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise GateError(f"manifest must be an object: {path}")
    return value


def verified_file(entry: dict, root: Path | None = None) -> Path:
    raw = Path(entry["path"])
    if root is not None:
        if raw.is_absolute() or ".." in raw.parts:
            raise GateError(
                "checkpoint payload paths must be relative without traversal"
            )
        path = local_path(root / raw)
        if not path.is_relative_to(root):
            raise GateError("checkpoint payload escapes its root")
    else:
        path = local_path(raw)
    if sha256(path) != entry.get("sha256"):
        raise GateError(f"SHA-256 differs: {path}")
    return path


def recipe(path: Path) -> dict:
    import yaml

    value = yaml.safe_load(path.read_text())
    required = {
        "data.rollout_batch_size": 256,
        "data.mini_rollout_batch_size": 256,
        "data.prompt_key": "problem",
        "data.answer_key": "answer",
        "data.image_key": "images",
        "data.filter_overlong_prompts": False,
        "algorithm.adv_estimator": "grpo",
        "algorithm.disable_kl": True,
        "algorithm.use_kl_loss": False,
        "algorithm.kl_coef": 0.0,
        "algorithm.online_filtering": False,
        "worker.actor.global_batch_size": 256,
        "worker.actor.ppo_epochs": 1,
        "worker.actor.optim.lr": 1e-6,
        "worker.actor.optim.strategy": "adamw_bf16",
        "worker.rollout.n": 8,
        "worker.actor.model.trust_remote_code": False,
        "worker.reward.reward_type": "batch",
        "worker.reward.reward_function_kwargs.format_weight": 0.1,
        "trainer.total_epochs": 1,
        "trainer.max_steps": None,
        "trainer.val_before_train": False,
        "trainer.val_freq": -1,
        "trainer.val_only": False,
        "trainer.find_last_checkpoint": False,
        "data.override_chat_template": None,
        "worker.rollout.name": "vllm",
        "data.train_files": "${oc.env:VINCICODER_RL_TRAIN_FILES}",
        "data.val_files": "${oc.env:VINCICODER_RL_TRAIN_FILES}",
        "data.image_dir": "${oc.env:VINCICODER_RL_IMAGE_DIR}",
        "data.format_prompt": "${oc.env:VINCICODER_VIRL_FORMAT_PROMPT}",
        "worker.actor.model.model_path": "${oc.env:VINCICODER_VIRL_CHECKPOINT}",
        "worker.reward.reward_function": "${oc.env:VINCICODER_VIRL_REWARD_FUNCTION}",
        "trainer.save_checkpoint_path": "${oc.env:VINCICODER_VIRL_OUTPUT_DIR}",
        "trainer.load_checkpoint_path": None,
        "worker.actor.model.tokenizer_path": None,
    }
    for name, variable in {
        "model_path": "DINO_MODEL_PATH",
        "reward_device": "REWARD_DEVICE",
        "image_dir": "RL_IMAGE_DIR",
        "render_runtime": "RENDER_RUNTIME",
        "render_worker": "RENDER_WORKER",
        "browser_root": "BROWSER_ROOT",
        "tex_root": "TEX_ROOT",
    }.items():
        required["worker.reward.reward_function_kwargs." + name] = (
            "${oc.env:VINCICODER_" + variable + "}"
        )
    for key, expected in required.items():
        actual = value
        for part in key.split("."):
            actual = actual[part]
        if actual != expected or (
            isinstance(expected, bool) and type(actual) is not bool
        ):
            raise GateError(f"locked ViRL recipe differs: {key}")
    if value["trainer"]["logger"] != ["console"]:
        raise GateError("the bounded entrypoint only permits console logging")
    return value


def check_source_policy(path: Path, expected_hash: str, published) -> None:
    """`published` is False, True (VinciCoder-8B) or a PUBLISHED_SOURCES kind."""
    if sha256(path) != expected_hash:
        raise GateError("source authorization registry digest differs")
    sources = {item["source_id"]: item for item in document(path)["sources"]}
    required = [
        ("hf://datasets/DocTron-Hub/VinciCoder-42k-RL", RL_REVISION),
        ("hf://models/facebook/dinov2-large", DINO_REVISION),
        ("hf://models/Qwen/Qwen3-VL-8B-Instruct", BASE_REVISION),
        (
            "hf://datasets/DocTron-Hub/VinciCoder-1.6M-SFT",
            "974a038fb6f695e7a935112d4df430926fc468b3",
        ),
    ]
    if published:
        required.append(
            PUBLISHED_SOURCES[
                (
                    published
                    if isinstance(published, str)
                    else "published_vincicoder_pilot"
                )
            ]
        )
    for source_id, revision in required:
        item = sources.get(source_id, {})
        if (
            item.get("revision") != revision
            or item.get("authorizations", {}).get("training") != "approved"
        ):
            raise GateError(f"research source authorization missing: {source_id}")


def check_native_sft(
    manifest: dict,
    receipt: dict,
    checkpoint: Path,
    source_checkpoint: Path,
    source_shards: list,
    pilot: bool,
) -> None:
    _native_export_unavailable()

    entries = {entry.get("path"): entry for entry in manifest.get("files", [])}
    if NATIVE_MANIFEST not in entries or NATIVE_TRAINER_STATE not in entries:
        raise GateError("native SFT export must carry its published manifest/state")
    publication = receipt.get("checkpoint_publication") or {}
    if (
        manifest.get("native_publication")
        != {
            key: publication.get(key)
            for key in ("prefix", "marker_sha256", "manifest_sha256", "global_step")
        }
        or manifest.get("full_research_epoch_completed")
        is not receipt.get("full_research_epoch_completed")
        or any(manifest.get(label) is not False for label in RESEARCH_LABELS)
    ):
        raise GateError("native SFT export binding/labels differ from its receipt")
    try:
        validate_native_sft_receipt(
            receipt,
            verified_file(entries[NATIVE_MANIFEST], checkpoint).read_bytes(),
            verified_file(entries[NATIVE_TRAINER_STATE], checkpoint).read_bytes(),
            source_shards,
            source_checkpoint,
            pilot=pilot,
        )
    except ValueError as error:
        raise GateError(f"native SFT receipt rejected: {error}") from error


def check_checkpoint(manifest: dict, *, pilot: bool, evidence_reader=None) -> Path:
    read_evidence = evidence_reader or document
    if manifest.get("schema_version") != 1:
        raise GateError("checkpoint manifest schema must be 1")
    count = manifest.get("parameter_count")
    if type(count) is not int or not 7_000_000_000 <= count <= 9_000_000_000:
        raise GateError("the entrypoint requires the exact 8B model class")
    checkpoint = local_path(manifest.get("checkpoint"), directory=True)
    kind = manifest.get("kind")
    if kind == "published_vincicoder_pilot":
        if not pilot or (manifest.get("model_id"), manifest.get("model_revision")) != (
            "DocTron-Hub/VinciCoder-8B",
            PUBLISHED_REVISION,
        ):
            raise GateError(
                "published VinciCoder is allowed only as the explicitly labeled pinned pilot"
            )
    elif kind == "published_vincicoder_sft":
        # Released SFT weights carry no training receipt of ours; provenance is
        # the pinned source revision plus the payload hashes checked below.
        if (manifest.get("model_id"), manifest.get("model_revision")) != (
            "DocTron-Hub/VinciCoder-8B-SFT",
            PUBLISHED_SFT_REVISION,
        ):
            raise GateError("published SFT start must be pinned VinciCoder-8B-SFT")
    elif kind == RESEARCH_EXPORT:
        # Our full32 native SFT step exported by a pinned eval job: provenance is
        # the base revision, the native publication and that job's receipt; its
        # long research windows keep every run from it research-labelled.
        if (
            (manifest.get("model_id"), manifest.get("model_revision"))
            != ("Qwen/Qwen3-VL-8B-Instruct", BASE_REVISION)
            or re.fullmatch(
                r"store://.+/native_sft32_[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}_step[1-9][0-9]*",
                str(manifest.get("native_publication")),
            )
            is None
            or re.fullmatch(r"[0-9a-f]{64}", str(manifest.get("export_receipt_sha256")))
            is None
            or manifest.get("sft_research_windows") is not True
        ):
            raise GateError("our SFT export start must pin its native provenance")
    elif kind == TRAINED_EXPORT:
        # Provenance: the published SFT it was trained from plus the export's
        # inference_model prefix, whose TRAINING_ARTIFACT.json pins the files.
        if (manifest.get("model_id"), manifest.get("model_revision")) != (
            "DocTron-Hub/VinciCoder-8B-SFT",
            PUBLISHED_SFT_REVISION,
        ) or (
            re.fullmatch(
                # Reruns (-r, -rc, -rt, -p2) and the cross-language arms (-xla..-xld)
                # keep their arm's training layout.
                r"store://.+/train_[bc]-(full|lora)(-r[ct]?|-p2|-xl[a-d])?_[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}"
                r"/training/[BC]-(full|lora)/inference_model",
                str(manifest.get("trained_prefix")),
            )
            is None
        ):
            raise GateError("3DCode export start must pin its B/C training run")
    elif kind in ("original_sft", "native_research_sft"):
        if (manifest.get("model_id"), manifest.get("model_revision")) != (
            "Qwen/Qwen3-VL-8B-Instruct",
            BASE_REVISION,
        ):
            raise GateError(
                "original SFT provenance must begin at the pinned Qwen3-VL-8B base"
            )
        receipt = read_evidence(verified_file(manifest["training_receipt"]))
        # Native research receipts keep their own schema (status PASS) and are
        # bound to their durable publication; kinds and schemas never mix.
        native = kind == "native_research_sft"
        if native != (receipt.get("status") == "PASS"):
            raise GateError("SFT checkpoint kind and training receipt schema differ")
        if not native and (
            receipt.get("status") != "passed"
            or receipt.get("training_started") is not True
            or receipt.get("global_step", 0) < 1
        ):
            raise GateError(
                "SFT-produced weights require a successful training receipt"
            )
        if not native and (
            receipt.get("model_revision") != BASE_REVISION
            or receipt.get("model_id") != manifest["model_id"]
        ):
            raise GateError("SFT receipt base provenance differs")
        source_checkpoint = local_path(
            manifest.get("source_checkpoint", checkpoint), directory=True
        )
        if native and source_checkpoint == checkpoint:
            raise GateError("native SFT weights require a consolidated HF export")
        if (
            not native
            and local_path(receipt.get("checkpoint"), directory=True)
            != source_checkpoint
        ):
            raise GateError("SFT receipt is for another checkpoint")
        if (
            source_checkpoint != checkpoint
            and manifest.get("exported_from_sharded_checkpoint") is not True
        ):
            raise GateError("export provenance missing")
        source_shards: list = []
        if source_checkpoint != checkpoint:
            parity = read_evidence(
                verified_file(manifest.get("consolidation_parity", {}))
            )
            if (
                parity.get("status") != "passed"
                or parity.get("all_tensors_bitwise_equal") is not True
                or parity.get("checkpoint") != str(checkpoint)
                or parity.get("source_checkpoint") != str(source_checkpoint)
                or parity.get("training_receipt") != manifest["training_receipt"]
            ):
                raise GateError("export/source tensor parity attestation differs")
            source_shards = parity.get("source_shards", [])
            if len(source_shards) < 2:
                raise GateError("export source-shard pins missing")
            for entry in source_shards:
                path = verified_file(entry)
                if not path.is_relative_to(source_checkpoint / "pytorch_model_fsdp_0"):
                    raise GateError("export source-shard pin escapes source checkpoint")
        if native:
            check_native_sft(
                manifest, receipt, checkpoint, source_checkpoint, source_shards, pilot
            )
        elif not pilot and (
            receipt.get("full_epoch_reproduction") is not True
            or receipt.get("pilot") is not False
        ):
            raise GateError(
                "full ViRL reproduction needs the completed original full-corpus SFT epoch"
            )
    else:
        raise GateError(
            "checkpoint must be SFT-produced or the explicitly pinned published pilot"
        )
    payload = manifest.get("files", [])
    if not payload or len({entry["path"] for entry in payload}) != len(payload):
        raise GateError("checkpoint payload manifest is missing or duplicated")
    paths = {entry["path"]: verified_file(entry, checkpoint) for entry in payload}
    required_files = [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
    ]
    if kind in ("published_vincicoder_sft", RESEARCH_EXPORT, TRAINED_EXPORT):
        # Its tokenizer_config carries no template; this file is the only copy.
        required_files.append("chat_template.jinja")
    for name in required_files:
        if name not in paths:
            raise GateError(f"checkpoint processor/tokenizer payload missing: {name}")
    if "model.safetensors.index.json" in paths:
        shards = set(
            document(paths["model.safetensors.index.json"])["weight_map"].values()
        )
        if not shards or not shards.issubset(paths):
            raise GateError("incomplete SFT checkpoint weight shards")
    elif "model.safetensors" not in paths:
        raise GateError(
            "a local HF checkpoint with actual safetensors weights is required"
        )
    config = document(paths["config.json"])
    text = config.get("text_config", {})
    if config.get("model_type") != "qwen3_vl" or (
        text.get("hidden_size"),
        text.get("num_hidden_layers"),
    ) != (4096, 36):
        raise GateError(
            "checkpoint config must be Qwen3-VL-8B; no tiny/random model fallback"
        )
    return checkpoint


def check_dino_payload(model: Path) -> None:
    """Check the same authorized local payload as the parent's lazy scorer."""
    assets = document(ROOT / "configs/dino_asset_manifest.json")["assets"]
    asset = next(item for item in assets if item["id"] == "dinov2-large")
    if asset["revision"] != DINO_REVISION:
        raise GateError("DINO revision differs")
    entries = {entry["path"]: entry for entry in asset["model_payload_hashes"]}
    for name in ("config.json", "model.safetensors"):
        if name not in entries:
            raise GateError("DINO payload manifest is incomplete")
        verified_file(entries[name], model)


def check_gates(manifest: dict, required: tuple[str, ...], bindings: dict) -> list[str]:
    gates = manifest.get("gates", {})
    pending = [
        name for name in FULL_GATES if gates.get(name, {}).get("status") != "passed"
    ]
    for name in required:
        gate = gates.get(name, {})
        if gate.get("status") != "passed" or not gate.get("evidence"):
            raise GateError(f"technical gate pending: {name}")
        evidence = [document(verified_file(entry)) for entry in gate["evidence"]]
        if not any(
            item.get("status") == "passed"
            and all(item.get(key) == value for key, value in bindings.items())
            for item in evidence
        ):
            raise GateError(
                f"technical gate evidence is for a different recipe/checkpoint: {name}"
            )
    return pending


def check_token_inventory(manifest: dict, name: str, bindings: dict) -> dict:
    required = {**bindings, "complete": True, "failures": 0, "overlong_prompts": 0}
    check_gates(manifest, (name,), required)
    for entry in manifest["gates"][name]["evidence"]:
        item = document(verified_file(entry))
        if item.get("status") != "passed" or any(
            item.get(key) != value for key, value in required.items()
        ):
            continue
        count = item.get("overlong_targets")
        limit = item.get(
            "target_length_limit",
            bindings["max_response_length"] if count == 0 else None,
        )
        if type(count) is int and count >= 0 and type(limit) is int and limit > 0:
            return {
                "reference_targets_overlong": count,
                "reference_target_length_limit": limit,
                "reference_targets_filtered": False,
                "reference_targets_used_as_policy_inputs": False,
            }
    raise GateError(
        "token inventory must explicitly report reference-target lengths/counts; targets are not silently filtered"
    )


def measured_grpo_update(item: dict) -> bool:
    steps, delta, lr = (
        item.get(key)
        for key in ("optimizer_steps", "trainable_parameter_delta_l2", "learning_rate")
    )
    return (
        item.get("kind") == "virl_grpo_update"
        and item.get("status") == "passed"
        and item.get("algorithm") == "grpo"
        and item.get("real_data") is True
        and item.get("loss_finite") is True
        and item.get("gradients_finite") is True
        and item.get("update_skipped") is False
        and type(steps) is int
        and steps >= 1
        and type(delta) in (int, float)
        and math.isfinite(delta)
        and delta > 0
        and type(lr) in (int, float)
        and math.isfinite(lr)
        and lr > 0
    )


def check_optimizer_evidence(manifest: dict, name: str, bindings: dict) -> None:
    evidence = [
        document(verified_file(entry)) for entry in manifest["gates"][name]["evidence"]
    ]
    for item in evidence:
        if all(
            item.get(key) == value for key, value in bindings.items()
        ) and measured_grpo_update(item):
            return
    raise GateError(
        "production compatibility requires an actual nonzero ViRL GRPO update; SFT/forward evidence does not pass"
    )


def check_pilot_model_preflight(
    manifest: dict, checkpoint: dict, bindings: dict, *, evidence_reader=None
) -> str:
    """Accept real SFT compatibility without requiring the future GRPO result."""
    gate = manifest.get("gates", {}).get("pilot_model_compatibility", {})
    if gate.get("status") != "passed" or not gate.get("evidence"):
        raise GateError("technical gate pending: pilot_model_compatibility")
    sft_entry = (
        checkpoint.get("training_receipt")
        if checkpoint.get("kind") == "original_sft"
        else None
    )
    sft_path = None
    if sft_entry:
        sft_path = verified_file(sft_entry)
        receipt = (evidence_reader or document)(sft_path)
        source = local_path(
            checkpoint.get("source_checkpoint", checkpoint["checkpoint"]),
            directory=True,
        )
        if (
            receipt.get("status") != "passed"
            or receipt.get("training_started") is not True
            or receipt.get("model_id") != "Qwen/Qwen3-VL-8B-Instruct"
            or receipt.get("model_revision") != BASE_REVISION
            or local_path(receipt.get("checkpoint"), directory=True) != source
            or receipt.get("runtime") not in ("local", "gpu4", "gpu2")
        ):
            raise GateError("SFT model preflight provenance/runtime differs")
        losses = [
            log["loss"] for log in receipt.get("log_history", []) if "loss" in log
        ]
        if not losses or any(
            type(loss) not in (int, float) or not math.isfinite(loss) for loss in losses
        ):
            raise GateError("SFT model preflight requires measured finite loss")
        step = receipt.get("global_step")
        updates = [
            update
            for report in receipt.get("optimizer_delta_reports", [])
            for update in report.get("updates", [])
            if update.get("step") == step
        ]

        def nonzero(update):
            rates = update.get("learning_rates", [])
            return (
                rates
                and all(
                    type(lr) in (int, float) and math.isfinite(lr) and lr > 0
                    for lr in rates
                )
                and any(
                    type(sample.get("changed_elements")) is int
                    and sample["changed_elements"] > 0
                    and type(sample.get("max_abs_delta")) in (int, float)
                    and math.isfinite(sample["max_abs_delta"])
                    and sample["max_abs_delta"] > 0
                    for sample in update.get("local_samples", [])
                )
            )

        if (
            type(step) is not int
            or step < 1
            or not any(nonzero(update) for update in updates)
        ):
            raise GateError(
                "SFT model preflight requires a measured nonzero positive-LR update at the receipt step"
            )
    for entry in gate["evidence"]:
        path = verified_file(entry)
        if (
            sft_path is not None
            and path == sft_path
            and entry.get("sha256") == sft_entry["sha256"]
        ):
            return "sft_model_preflight"
        item = document(path)
        if (
            item.get("kind") == "model_forward_compatibility"
            and item.get("status") == "passed"
            and item.get("forward_finite") is True
            and all(item.get(key) == value for key, value in bindings.items())
        ):
            return "model_forward_compatibility"
    raise GateError(
        "pilot requires same-checkpoint SFT preflight or bound forward-compatibility evidence"
    )


def check_postpilot_evidence(plan: dict, entry: dict) -> dict:
    """Validate externally measured results, never infer success from exit code."""
    item = document(verified_file(entry))
    if (
        not plan.get("pilot")
        or not measured_grpo_update(item)
        or item["optimizer_steps"] != 1
        or any(
            item.get(key) != value for key, value in plan["postpilot_bindings"].items()
        )
    ):
        raise GateError(
            "post-pilot acceptance requires fresh, bound, finite nonzero GRPO update evidence"
        )
    if plan["postpilot_bindings"].get("resume"):
        from tricoder.training.resume import validate_restore_reports

        validate_restore_reports(
            item.get("rank_reports", []),
            plan["postpilot_bindings"]["resume"],
            item.get("resume_driver", {}),
        )
        if (
            item.get("native_restore_resume_verified") is not True
            or item.get("global_step") != 2
        ):
            raise GateError(
                "native restored state and new global step2 update required"
            )
    return item


def check_conversion(receipt: dict, image_dir: Path, *, pilot: bool) -> Path:
    if (
        receipt.get("source_revision") != RL_REVISION
        or receipt.get("schema_version") != 1
    ):
        raise GateError("converted corpus revision/schema differs")
    if (
        receipt.get("conversion_complete") is not True
        or receipt.get("rows_dropped") != 0
    ):
        raise GateError(
            "conversion must preserve all source rows, including quarantine"
        )
    if receipt.get("rows") != RL_ROWS or receipt.get("expected_rows") != RL_ROWS:
        raise GateError("converted RL inventory must contain all 42,835 released rows")
    if local_path(receipt.get("image_dir"), directory=True) != image_dir:
        raise GateError("data.image_dir differs from the conversion receipt")
    root = local_path(receipt.get("output_dir"), directory=True)
    if not pilot and (
        receipt.get("training_ready") is not True
        or receipt.get("missing_images") != 0
        or receipt.get("all_images_readable") is not True
    ):
        raise GateError(
            f"full corpus image gate pending: {receipt.get('missing_images')} missing/invalid images"
        )
    inventory = receipt.get("shards", [])
    expected = {
        "chart2code.parquet": 11477,
        "chemdraw.parquet": 2000,
        "icon2svg.parquet": 10000,
        "img2tex.parquet": 10000,
        "web2html.parquet": 9358,
    }
    if (
        len(inventory) != 5
        or {entry.get("output"): entry.get("output_rows") for entry in inventory}
        != expected
    ):
        raise GateError("converted shard inventory differs from the released corpus")
    for entry in inventory:
        verified_file({"path": entry["output"], "sha256": entry["output_sha256"]}, root)
    return root


def _parquet_row(path: Path, index: int) -> dict:
    import pyarrow.parquet as pq

    parquet, offset = pq.ParquetFile(path), 0
    for group in range(parquet.num_row_groups):
        size = parquet.metadata.row_group(group).num_rows
        if offset <= index < offset + size:
            return parquet.read_row_group(group).slice(index - offset, 1).to_pylist()[0]
        offset += size
    raise GateError("pilot source row index is out of bounds")


def check_pilot(
    pilot: dict,
    receipt: dict,
    converted: Path,
    image_dir: Path,
    supplement: tuple[dict, list[Path]] | None = None,
) -> Path:
    if (
        pilot.get("authorized") is not True
        or pilot.get("real_data") is not True
        or pilot.get("max_steps") != 1
    ):
        raise GateError(
            "pilot must explicitly authorize exactly one real-data GRPO update"
        )
    if (
        pilot.get("source_revision") != RL_REVISION
        or local_path(pilot.get("image_dir"), directory=True) != image_dir
    ):
        raise GateError("pilot source/image root differs")
    rows = pilot.get("rows")
    if type(rows) is not int or not 1 <= rows <= 8:
        raise GateError("bounded pilot must contain 1..8 real source records")
    data = verified_file({"path": pilot["data_path"], "sha256": pilot["data_sha256"]})
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(data)
    if data.suffix != ".parquet" or parquet.metadata.num_rows != rows:
        raise GateError("pilot parquet row count differs")
    # shard: (source parquet, source_row_id prefix, images allowed per row)
    sources = {
        entry["output"]: (converted / entry["output"], RL_REVISION, {1})
        for entry in receipt["shards"]
    }
    if supplement is not None:
        allowed = set(range(supplement[0]["max_images_per_row"] + 1))
        sources.update((path.name, (path, "stage2", allowed)) for path in supplement[1])
    seen = set()
    for record in parquet.read().to_pylist():
        if record.get("source_row_id") in seen:
            raise GateError("pilot contains duplicate source rows")
        seen.add(record.get("source_row_id"))
        shard, index = record.get("source_shard"), record.get("source_row_index")
        if shard not in sources or type(index) is not int or index < 0:
            raise GateError("pilot record lacks released source coordinates")
        path, prefix, counts = sources[shard]
        source = _parquet_row(path, index)
        if (
            record != source
            or record.get("source_row_id") != f"{prefix}:{shard}:{index}"
        ):
            raise GateError("pilot row differs from the lossless converted source")
        images = record.get("images") or []
        hashes = record.get("image_sha256", "").split(",") if images else []
        if (
            record.get("image_status") != ("readable" if images else "no_image")
            or record.get("conversion_error")
            or len(images) not in counts
            or len(hashes) != len(images)
        ):
            raise GateError("pilot selects a missing/invalid image row")
        if (
            not isinstance(record.get("problem"), str)
            or record["problem"].count("<image>") != len(images)
            or not isinstance(record.get("answer"), str)
            or not record["answer"].strip()
        ):
            raise GateError("pilot multimodal prompt/target is invalid")
        for name, digest in zip(images, hashes):
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise GateError(
                    "converted pilot image paths must be relative to data.image_dir"
                )
            image = verified_file(
                {"path": path.as_posix(), "sha256": digest}, image_dir
            )
            from PIL import Image

            with Image.open(image) as decoded:
                decoded.verify()
    return data


def discover_device_names(*, node_inventory: bool = False) -> list[str]:
    """Read actual CUDA devices in a short-lived child, without a vendor CLI.

    The isolated child avoids initializing CUDA in the driver before Ray forks.
    No tensor, model, generated program, privileged mount or fallback is used.
    """
    code = (
        "import json, torch; "
        "print(json.dumps({'cuda_available': torch.cuda.is_available(), "
        "'device_names': [torch.cuda.get_device_name(i) "
        "for i in range(torch.cuda.device_count())]}))"
    )
    environment = dict(os.environ)
    if node_inventory:
        # Ray gives a CPU-only inspection task an empty logical CUDA mask.
        # Match the former node-wide nvidia-smi inventory only in this
        # short-lived read-only child. Parent/model-worker masks never change.
        environment.pop("CUDA_VISIBLE_DEVICES", None)
    probe = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
        env=environment,
    )
    try:
        value = json.loads(probe.stdout)
    except (ValueError, TypeError) as error:
        raise GateError("actual CUDA device inventory is malformed") from error
    names = value.get("device_names") if isinstance(value, dict) else None
    if (
        not isinstance(value, dict)
        or value.get("cuda_available") is not True
        or not isinstance(names, list)
        or not 1 <= len(names) <= 16
        or any(not isinstance(name, str) or not name.strip() for name in names)
    ):
        raise GateError("actual visible CUDA device inventory is missing/invalid")
    return names


def validate_hardware(
    runtime: str, *, pilot: bool, machine: str, names: list[str], resource_class: str
) -> None:
    """Accepted device names come from $TRICODER_ACCELERATOR_DEVICE_NAMES (any
    CUDA device when unset); `machine` is recorded by callers, not restricted."""
    if not names:
        raise GateError("CUDA GPUs are required")
    if runtime == "local":
        if not pilot:
            raise GateError("local execution permits only an explicit 8B pilot")
    elif runtime in {"gpu4", "gpu2"}:
        from tricoder.training.sft.resources import (
            REMOTE_ACCELERATOR_DEVICE_NAMES,
            REMOTE_RESOURCE_ACCELERATORS,
        )

        allowed_names = {
            name.casefold() for name in REMOTE_ACCELERATOR_DEVICE_NAMES[runtime.upper()]
        }
        if REMOTE_RESOURCE_ACCELERATORS.get(resource_class, "").casefold() != runtime or (
            allowed_names
            and any(name.strip().casefold() not in allowed_names for name in names)
        ):
            raise GateError(
                "remote execution requires a matching gpu4/gpu2 allocation and devices"
            )
    else:
        raise GateError("no CPU trainer or accelerator fallback is permitted")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    result.add_argument(
        "--config", type=Path, default=ROOT / "configs/grpo_virl_8b.yaml"
    )
    for name in (
        "conversion-receipt",
        "checkpoint-manifest",
        "gate-manifest",
        "dino-model-path",
        "image-dir",
        "render-runtime",
        "render-worker",
        "browser-root",
        "tex-root",
        "output-dir",
    ):
        result.add_argument("--" + name, type=Path, required=True)
    result.add_argument(
        "--source-policy", type=Path, default=ROOT / "configs/source_use_policy.json"
    )
    result.add_argument(
        "--reward-device",
        default="cuda:0",
        help="logical device inside the separately reserved Ray reward worker",
    )
    result.add_argument(
        "--reward-gpus",
        type=int,
        choices=(1, 4),
        default=1,
        help="scorer GPUs of the reward worker (4: the whole reward node)",
    )
    result.add_argument(
        "--runtime", choices=("gpu4", "gpu2", "local"), default="gpu4"
    )
    result.add_argument(
        "--pilot",
        action="store_true",
        help="requires gates.pilot manifest; exactly one GRPO update",
    )
    result.add_argument("--actor-gpus-per-node", type=int, default=None)
    result.add_argument("--nnodes", type=int, default=None)
    result.add_argument("--tensor-parallel-size", type=int, default=None)
    result.add_argument("--render-backend", choices=("local", "sandbox"), default="local")
    result.add_argument("--sandbox-cli", type=Path)
    result.add_argument("--sandbox-runtime-uri")
    result.add_argument("--sandbox-runtime-sha256")
    result.add_argument("--checkpoint-relocation-manifest", type=Path)
    result.add_argument("--checkpoint-relocation-sha256")
    result.add_argument("--resume-contract", type=Path)
    result.add_argument("--resume-contract-sha256")
    # Multi-node research resume: the orchestrator staged and SHA-checked every
    # file of one published checkpoint under this root on every node.
    result.add_argument("--resume-root", type=Path)
    result.add_argument("--resume-step", type=int)
    result.add_argument("--native-config", type=Path)
    result.add_argument("--native-phase", choices=("seed", "continue"))
    result.add_argument("--native-external-contract", type=Path)
    result.add_argument("--native-external-contract-sha256")
    result.add_argument("--native-external-root", type=Path)
    result.add_argument(
        "--native-config-sha256",
        help="canonical semantic SHA of the explicit native research config",
    )
    result.add_argument(
        "--native-short-restore",
        action="store_true",
        help="opt-in pilot: save step 1, invoke the native loader, then update step 2",
    )
    result.add_argument(
        "--stage2-supplement-receipt",
        type=Path,
        help="stage 2: R, TikZ and 3D rows extracted beside --image-dir",
    )
    result.add_argument("--reward-aggregation", choices=("sum", "gdpo"), default="sum")
    result.add_argument("--task-subset", choices=sorted(TASK_SUBSETS))
    result.add_argument("--max-steps", type=int)
    # Normalization ablations and diagnostics.
    result.add_argument("--adv-norm", choices=("batch", "task"))
    result.add_argument("--adv-task-balance", action="store_true")
    result.add_argument("--reward-dump", action="store_true")
    # Reward terms: the SVG SSIM term and the 3D
    # geometry term's reference surface samples (tricoder.rewards.grpo_reward).
    result.add_argument("--svg-ssim", action="store_true")
    result.add_argument("--geometry", type=Path)
    # Structure terms: the data pipeline's reference
    # table for tricoder.rewards.grpo_reward.StructureTerms.
    result.add_argument("--structure-references", type=Path)
    # Text-to-3D part-geometry ablation: the part
    # table for tricoder.rewards.grpo_reward (VINCICODER_3D_PARTS).
    result.add_argument("--part-geometry", type=Path)
    # Image-to-3D silhouette ablation:
    # VINCICODER_3D_SILHOUETTE for tricoder.rewards.grpo_reward.
    result.add_argument("--image-silhouette", action="store_true")
    # Coverage-preserving GRPO ablation: temperature
    # 1.0 and 16 samples per prompt over 128 prompts per step, the same 2,048
    # samples as the main run's 256 x 8; the actor scores at the rollout temperature.
    result.add_argument("--coverage", action="store_true")
    # swd geometry ablation: VINCICODER_3D_SWD for
    # tricoder.rewards.grpo_reward; it needs the geometry reference (--geometry).
    result.add_argument("--swd-geometry", action="store_true")
    # A second training seed: data shuffle and rollout
    # sampling seeds (recipe: 1). Unbound: it changes no code path, so the seeds
    # share one acceptance.
    result.add_argument("--train-seed", type=int, choices=(2,))
    # Gradient-conflict diagnostic: GRAD_CONFLICT_
    # STEPS steps with per-family gradients kept apart; unbound like the seed
    # (the applied update is the unchanged full gradient).
    result.add_argument("--grad-conflict", action="store_true")
    # Stage-2 cross-language synergy: the paired
    # pool's reward through tricoder.training.synergy at weight λ (0: the logged
    # control); unbound like the seed, so both arms share one acceptance.
    result.add_argument("--xlang-synergy", type=float)
    result.add_argument("--execute", action="store_true")
    return result


def render_environment(args) -> dict[str, str]:
    """Bind remote renderer transport without a training-container user bus."""
    backend = getattr(args, "render_backend", "local")
    result = {
        "VINCICODER_RENDER_BACKEND": backend,
        "VINCICODER_RENDER_WORKER": str(local_path(args.render_worker)),
    }
    if backend == "local":
        if any(
            getattr(args, key, None)
            for key in ("sandbox_cli", "sandbox_runtime_uri", "sandbox_runtime_sha256")
        ):
            raise GateError("sandbox options require the explicit sandbox renderer backend")
        for name, raw in (
            ("RENDER_RUNTIME", args.render_runtime),
            ("BROWSER_ROOT", args.browser_root),
            ("TEX_ROOT", args.tex_root),
        ):
            result["VINCICODER_" + name] = str(local_path(raw, directory=True))
        return result
    if backend != "sandbox":
        raise GateError("unknown renderer backend")
    client = local_path(getattr(args, "sandbox_cli", None))
    # Optionally pin the executor client binary (TRICODER_SANDBOX_CLI_SHA256).
    expected_client = os.environ.get("TRICODER_SANDBOX_CLI_SHA256")
    if args.runtime not in {"gpu4", "gpu2"} or (
        expected_client and sha256(client) != expected_client
    ):
        raise GateError("RL sandbox rollout requires a cluster runtime and the pinned client")
    from tricoder.sandbox.runtimes import (
        SANDBOX_BROWSER_SHA,
        SANDBOX_BROWSER_URI,
        SANDBOX_PYPLOT_SHA,
        SANDBOX_PYPLOT_URI,
        SANDBOX_PYTHON_SHA,
        SANDBOX_PYTHON_URI,
        SANDBOX_SHA,
        SANDBOX_URI,
    )

    if (
        getattr(args, "sandbox_runtime_uri", None),
        getattr(args, "sandbox_runtime_sha256", None),
    ) != (SANDBOX_URI, SANDBOX_SHA):
        raise GateError("ViRL sandbox requires the measured LaTeX-route runtime pin")
    result.update(
        VINCICODER_SANDBOX_CLI=str(client),
        VINCICODER_SANDBOX_RUNTIME_URI=SANDBOX_URI,
        VINCICODER_SANDBOX_RUNTIME_SHA256=SANDBOX_SHA,
        # Every language but LaTeX (squarify charts, RDKit/Indigo ChemDraw, SVG, HTML).
        VINCICODER_SANDBOX_PYTHON_RUNTIME_URI=SANDBOX_PYTHON_URI,
        VINCICODER_SANDBOX_PYTHON_RUNTIME_SHA256=SANDBOX_PYTHON_SHA,
        VINCICODER_SANDBOX_BROWSER_RUNTIME_URI=SANDBOX_BROWSER_URI,
        VINCICODER_SANDBOX_BROWSER_RUNTIME_SHA256=SANDBOX_BROWSER_SHA,
        VINCICODER_SANDBOX_PYPLOT_RUNTIME_URI=SANDBOX_PYPLOT_URI,
        VINCICODER_SANDBOX_PYPLOT_RUNTIME_SHA256=SANDBOX_PYPLOT_SHA,
        # One archive download serves six LaTeX/HTML/chemistry programs.
        VINCICODER_RENDER_BATCH="6",
    )
    # Locked recipe kwargs require these names, but sandbox never executes their
    # contents; the sole runtime is the pinned isolated guest archive.
    result.update(
        {
            "VINCICODER_" + name: str(client.parent)
            for name in ("RENDER_RUNTIME", "BROWSER_ROOT", "TEX_ROOT")
        }
    )
    return result


def renderer_settings_from_environment(environment):
    from tricoder.rewards.grpo_reward import reward_settings

    return reward_settings(
        model_path=environment["VINCICODER_DINO_MODEL_PATH"],
        reward_device=environment["VINCICODER_REWARD_DEVICE"],
        reward_devices=environment.get("VINCICODER_REWARD_DEVICES"),
        image_dir=environment["VINCICODER_RL_IMAGE_DIR"],
        render_worker=environment["VINCICODER_RENDER_WORKER"],
        render_runtime=environment["VINCICODER_RENDER_RUNTIME"],
        browser_root=environment["VINCICODER_BROWSER_ROOT"],
        tex_root=environment["VINCICODER_TEX_ROOT"],
        render_backend=environment.get("VINCICODER_RENDER_BACKEND", "local"),
        sandbox_cli=environment.get("VINCICODER_SANDBOX_CLI"),
        sandbox_runtime_uri=environment.get("VINCICODER_SANDBOX_RUNTIME_URI"),
        sandbox_runtime_sha256=environment.get("VINCICODER_SANDBOX_RUNTIME_SHA256"),
        sandbox_python_runtime_uri=environment.get("VINCICODER_SANDBOX_PYTHON_RUNTIME_URI"),
        sandbox_python_runtime_sha256=environment.get(
            "VINCICODER_SANDBOX_PYTHON_RUNTIME_SHA256"
        ),
        sandbox_browser_runtime_uri=environment.get("VINCICODER_SANDBOX_BROWSER_RUNTIME_URI"),
        sandbox_browser_runtime_sha256=environment.get(
            "VINCICODER_SANDBOX_BROWSER_RUNTIME_SHA256"
        ),
        sandbox_pyplot_runtime_uri=environment.get("VINCICODER_SANDBOX_PYPLOT_RUNTIME_URI"),
        sandbox_pyplot_runtime_sha256=environment.get(
            "VINCICODER_SANDBOX_PYPLOT_RUNTIME_SHA256"
        ),
        render_batch=int(environment.get("VINCICODER_RENDER_BATCH", "1")),
    )


def build_plan(args) -> tuple[dict, dict[str, str]]:
    # Both fleets retain sixteen actor GPUs, with the reward GPU separate.
    # Native host shapes differ; explicit bounded-pilot overrides are preserved.
    host_gpus = 2 if args.runtime == "gpu2" else 4
    if args.actor_gpus_per_node is None:
        args.actor_gpus_per_node = host_gpus
    if args.nnodes is None:
        args.nnodes = 16 // host_gpus
    if args.tensor_parallel_size is None:
        args.tensor_parallel_size = host_gpus
    config = local_path(args.config)
    cfg = recipe(config)
    native = None
    native_path, native_sha = (
        getattr(args, "native_config", None),
        getattr(args, "native_config_sha256", None),
    )
    native_phase = getattr(args, "native_phase", None)
    native_external = tuple(
        getattr(args, name, None)
        for name in (
            "native_external_contract",
            "native_external_contract_sha256",
            "native_external_root",
        )
    )
    if (
        native_phase is not None
        and native_phase not in ("seed", "continue")
        or native_phase is not None
        and (
            not native_path
            or not args.pilot
            or getattr(args, "native_short_restore", False)
        )
        or (native_phase == "continue")
        != all(value is not None for value in native_external)
        or any(value is not None for value in native_external)
        and native_phase != "continue"
        or native_phase == "continue"
        and any(value is None for value in native_external)
    ):
        raise GateError(
            "native seed/continue is pilot-only and needs all external pins only for continue"
        )
    if (
        bool(native_path) != bool(native_sha)
        or getattr(args, "native_short_restore", False)
        and (not native_path or not args.pilot)
    ):
        raise GateError(
            "native research needs its config/pin together; short restore is pilot-only"
        )
    if native_path:
        _native_research_unavailable()

        native = read_config(local_path(native_path), native_sha)
        cfg["data"].update(
            max_prompt_length=native.max_prompt_tokens,
            max_response_length=native.max_response_tokens,
            min_pixels=native.min_pixels,
            max_pixels=native.max_pixels,
        )
    if args.runtime == "local" and (
        not args.pilot or args.nnodes != 1 or args.actor_gpus_per_node > 3
    ):
        raise GateError(
            "local four-GPU development requires --pilot, one node, and a separate reward GPU"
        )
    actor_gpus = args.actor_gpus_per_node * args.nnodes
    if (
        args.nnodes < 1
        or args.actor_gpus_per_node < 1
        or args.tensor_parallel_size < 1
        or args.actor_gpus_per_node % args.tensor_parallel_size
    ):
        raise GateError(
            "actor topology must divide into complete vLLM tensor-parallel groups"
        )
    if cfg["worker"]["reward"]["num_gpus"] != 1 or args.reward_device != "cuda:0":
        raise GateError("the recipe reward worker must start from Ray-local cuda:0")
    gate_path, checkpoint_path, conversion_path = map(
        local_path,
        (args.gate_manifest, args.checkpoint_manifest, args.conversion_receipt),
    )
    gates, checkpoint_manifest, conversion = map(
        document, (gate_path, checkpoint_path, conversion_path)
    )
    binding = {
        "recipe_sha256": sha256(config),
        "checkpoint_manifest_sha256": sha256(checkpoint_path),
        "conversion_receipt_sha256": sha256(conversion_path),
    }
    supplement_path = getattr(args, "stage2_supplement_receipt", None)
    if supplement_path:
        supplement_path = local_path(supplement_path)
        binding["stage2_supplement_receipt_sha256"] = sha256(supplement_path)
    for key in (
        "task_subset",
        "max_steps",
        "adv_norm",
        "adv_task_balance",
        "reward_dump",
        "svg_ssim",
        "image_silhouette",
        "coverage",
        "swd_geometry",
    ):
        if getattr(args, key, None):
            if not supplement_path:
                raise GateError(key + " needs the stage-2 supplement")
            binding[key] = getattr(args, key)
    if getattr(args, "geometry", None):
        if not supplement_path:
            raise GateError("geometry needs the stage-2 supplement")
        binding["geometry_sha256"] = sha256(local_path(args.geometry))
    if getattr(args, "structure_references", None):
        if not supplement_path:
            raise GateError("structure references need the stage-2 supplement")
        binding["structure_references_sha256"] = sha256(
            local_path(args.structure_references)
        )
    if getattr(args, "part_geometry", None):
        if not supplement_path:
            raise GateError("the part geometry needs the stage-2 supplement")
        binding["part_geometry_sha256"] = sha256(local_path(args.part_geometry))
    relocation = None
    relocation_path = getattr(args, "checkpoint_relocation_manifest", None)
    relocation_sha = getattr(args, "checkpoint_relocation_sha256", None)
    if bool(relocation_path) != bool(relocation_sha):
        raise GateError(
            "checkpoint relocation requires both reviewed manifest and external SHA"
        )
    if relocation_path:
        from tricoder.training.sft_export_transport import load_relocated_export

        relocation = load_relocated_export(
            local_path(relocation_path),
            relocation_sha,
            expected_attested_sha256=binding["checkpoint_manifest_sha256"],
            pilot=args.pilot,
        )
        checkpoint_manifest = relocation.manifest
    if (
        gates.get("schema_version") != 1
        or gates.get("source_revision") != RL_REVISION
        or any(gates.get(key) != value for key, value in binding.items())
    ):
        raise GateError("technical gate manifest identity differs")
    kind = checkpoint_manifest.get("kind")
    published_sft = kind in (
        "published_vincicoder_sft",
        RESEARCH_EXPORT,
        TRAINED_EXPORT,
    )
    # Released-SFT (or our research-window SFT) start outside a pilot is a
    # labelled research experiment: the faithful-chain validation baseline and
    # topology feasibility stay pending (feasibility is measured by the run
    # itself), never silently passed.
    research = published_sft and not args.pilot
    check_source_policy(
        local_path(args.source_policy),
        gates.get("source_policy_sha256", ""),
        kind if kind in PUBLISHED_SOURCES else False,
    )
    full_gates = tuple(
        (
            "gpu4_feasibility"
            if args.runtime == "gpu4" and name == "gpu2_feasibility"
            else name
        )
        for name in FULL_GATES
    )
    if args.pilot:
        required = tuple(
            name for name in PILOT_GATES if name != "pilot_model_compatibility"
        )
    elif research:
        required = tuple(
            name
            for name in full_gates
            if name not in {"validation_baseline", "model_compatibility"}
            and not name.endswith("_feasibility")
        )
    else:
        required = full_gates
    pending = check_gates(gates, required, binding)
    if args.runtime == "gpu4":
        pending = [name for name in pending if name != "gpu2_feasibility"]
        if (
            gates.get("gates", {}).get("gpu4_feasibility", {}).get("status")
            != "passed"
        ):
            pending.append("gpu4_feasibility")
    image_dir = local_path(args.image_dir, directory=True)
    converted = check_conversion(conversion, image_dir, pilot=args.pilot)
    supplement = (
        stage2_supplement(supplement_path, image_dir) if supplement_path else None
    )
    checkpoint = check_checkpoint(
        checkpoint_manifest,
        pilot=args.pilot,
        evidence_reader=relocation.evidence_document if relocation else None,
    )
    research_labels = {}
    if checkpoint_manifest["kind"] == "native_research_sft":
        _native_export_unavailable()

        # The plan and postpilot evidence inherit the SFT research labels.
        research_labels = {
            label: checkpoint_manifest[label] for label in RESEARCH_LABELS
        }
    elif published_sft:
        ours = kind == RESEARCH_EXPORT
        research_labels = {
            "published_sft_start": kind == "published_vincicoder_sft",
            "sft_stage_reproduced": ours,
            "labelled_repair_rows": conversion.get("labelled_repair_rows", 0),
        }
        if ours:
            research_labels["sft_research_windows"] = True
            research_labels["native_publication"] = checkpoint_manifest[
                "native_publication"
            ]
        if kind == TRAINED_EXPORT:
            research_labels["three_dcode_start"] = checkpoint_manifest["trained_prefix"]
    data = (
        check_pilot(
            gates.get("pilot", {}), conversion, converted, image_dir, supplement
        )
        if args.pilot
        else converted
    )
    prompts = gates["pilot"]["rows"] if args.pilot else 256
    if prompts % actor_gpus or prompts * 8 % actor_gpus:
        raise GateError(
            "prompt and sampled rollout batches must divide actor GPUs for distributed rollout and one PPO update"
        )
    prompt_file = local_path(
        ROOT / "third_party/VinciCoder/examples/format_prompt/vision.jinja"
    )
    data_binding = {
        **binding,
        "data_path": str(data),
        "image_dir": str(image_dir),
        "format_prompt_sha256": sha256(prompt_file),
        **{
            key: cfg["data"][key]
            for key in (
                "max_prompt_length",
                "max_response_length",
                "min_pixels",
                "max_pixels",
            )
        },
    }
    if args.pilot:
        data_binding["data_sha256"] = gates["pilot"]["data_sha256"]
    token_gate = "pilot_token_inventory" if args.pilot else "token_inventory"
    token_report = check_token_inventory(gates, token_gate, data_binding)
    runtime_binding = {
        **binding,
        "runtime": args.runtime,
        "actor_gpus_per_node": args.actor_gpus_per_node,
        "nnodes": args.nnodes,
        "tensor_parallel_size": args.tensor_parallel_size,
        "reward_gpus": args.reward_gpus,
    }
    model_gate = "pilot_model_compatibility" if args.pilot else "model_compatibility"
    if args.pilot:
        preflight_kind = check_pilot_model_preflight(
            gates,
            checkpoint_manifest,
            runtime_binding,
            evidence_reader=relocation.evidence_document if relocation else None,
        )
    elif research:
        # A measured GRPO update on this checkpoint/recipe/corpus and runtime
        # family, at the smaller acceptance topology (recorded, not hidden).
        preflight_kind = "virl_grpo_update_other_topology"
        identity = {**binding, "runtime": args.runtime}
        if native is None:
            check_gates(gates, (model_gate,), identity)
            check_optimizer_evidence(gates, model_gate, identity)
        else:
            _native_research_unavailable()

            references = gates.get("gates", {}).get(model_gate, {}).get("evidence", [])
            if len(references) != 1:
                raise GateError(
                    "native full research needs one externally pinned restored-update acceptance"
                )
            evidence = references[0]
            validate_acceptance(
                read_evidence(local_path(evidence["path"]), evidence["sha256"]),
                native,
                args.runtime,
                source_sha256(),
            )
            preflight_kind = "native_research_restored_grpo_other_topology"
    else:
        preflight_kind = "virl_grpo_update"
        check_gates(gates, (model_gate,), runtime_binding)
        check_optimizer_evidence(gates, model_gate, runtime_binding)
        feasibility_gate = (
            "gpu4_feasibility" if args.runtime == "gpu4" else "gpu2_feasibility"
        )
        check_gates(gates, (feasibility_gate,), runtime_binding)
    dino = local_path(args.dino_model_path, directory=True)
    check_dino_payload(dino)
    output = args.output_dir
    if not output.is_absolute() or output.resolve() in (ROOT, Path("/"), Path.home()):
        raise GateError("output must be an explicit run directory")
    if output.exists() and any(output.iterdir()):
        raise GateError(
            "output run directory must be empty; automatic resume is disabled"
        )
    environment = {
        "VINCICODER_RL_TRAIN_FILES": str(data),
        "VINCICODER_RL_IMAGE_DIR": str(image_dir),
        "VINCICODER_VIRL_CHECKPOINT": str(checkpoint),
        "VINCICODER_VIRL_OUTPUT_DIR": str(output.resolve()),
        "VINCICODER_VIRL_FORMAT_PROMPT": str(prompt_file),
        "VINCICODER_VIRL_REWARD_FUNCTION": str(
            ROOT / "tricoder/rewards/grpo_reward.py"
        )
        + ":compute_score",
        "VINCICODER_DINO_MODEL_PATH": str(dino),
        "VINCICODER_VIRL_CONVERSION_RECEIPT": str(conversion_path),
        "VINCICODER_REWARD_DEVICE": args.reward_device,
        "VINCICODER_REWARD_DEVICES": ",".join(
            f"cuda:{index}" for index in range(args.reward_gpus)
        ),
        **render_environment(args),
        "PYTHONPATH": os.pathsep.join(
            (
                str(ROOT / "third_party/VinciCoder"),
                str(ROOT),
            )
        ),
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "MODELSCOPE_OFFLINE": "1",
        "USE_MODELSCOPE_HUB": "0",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "WANDB_MODE": "disabled",
        "TOKENIZERS_PARALLELISM": "false",
        # The pinned vLLM external launcher requires in-process V1; it also
        # exposes the actual model executor for upstream FSDP weight sync.
        "VLLM_USE_V1": "1",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "OMP_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    overrides = {
        "trainer.nnodes": args.nnodes,
        "trainer.n_gpus_per_node": args.actor_gpus_per_node,
        "worker.rollout.tensor_parallel_size": args.tensor_parallel_size,
    }
    environment["VINCICODER_REWARD_AGGREGATION"] = args.reward_aggregation
    if supplement is not None:
        # Stage 2: R/TikZ rewards render as
        # FigCodeBench does and 3D rows take the 3D reward. Every prompt samples
        # at temperature 0.7, untruncated. The actor
        # scores log-probs at the rollout temperature, so sampling and gradient
        # use one distribution. Run 6d83d53b sampled 3D/FCB prompts at 0.7 with
        # top-p 0.8 and top-k 20 (tricoder.training.sampling) but scored them at
        # 1.0 untruncated; the tail it never sampled grew, and entropy rose from
        # step ~80 until the run collapsed.
        receipt = supplement[0]
        environment.update(
            VINCICODER_STAGE2_SUPPLEMENT_RECEIPT=str(supplement_path),
            VINCICODER_REWARD_FIGCODEBENCH="1",
            VINCICODER_3DCB_ROOT=str(
                local_path(image_dir.parent / receipt["threedcb_root"], directory=True)
            ),
        )
        overrides["worker.rollout.limit_images"] = receipt["max_images_per_row"]
        overrides["worker.rollout.temperature"] = 0.7
        overrides["worker.rollout.top_p"] = 1.0
        overrides["worker.rollout.top_k"] = -1
        prompts_per_step = 128 if args.coverage else 256
        if args.coverage:
            overrides.update(
                {
                    "worker.rollout.temperature": 1.0,
                    "worker.rollout.n": 16,
                    "data.rollout_batch_size": prompts_per_step,
                    "data.mini_rollout_batch_size": prompts_per_step,
                    "worker.actor.global_batch_size": prompts_per_step,
                }
            )
        if args.task_subset:
            environment["VINCICODER_TASK_SUBSET"] = args.task_subset
        if args.grad_conflict and args.max_steps:
            raise GateError("the grad-conflict diagnostic sets its own steps")
        if args.max_steps:
            rows = sum(
                entry["output_rows"]
                for entry in receipt["shards"]
                if args.task_subset is None
                or entry["task"] in TASK_SUBSETS[args.task_subset]
            ) + (
                receipt.get("virl_keep", {}).get("rows", RL_ROWS)
                if args.task_subset in (None, "2d")
                else 0
            )
            if not rows:
                raise GateError("the task subset selects no training rows")
            overrides["trainer.max_steps"] = args.max_steps
            # Enough epochs for max_steps steps of prompts_per_step prompts.
            overrides["trainer.total_epochs"] = -(
                -args.max_steps * prompts_per_step // rows
            )
        # tricoder.training.advantage and the reward dump (unset: GRPO, no dump).
        if args.adv_norm:
            environment["VINCICODER_ADV_NORM"] = args.adv_norm
        if args.adv_task_balance:
            environment["VINCICODER_ADV_TASK_BALANCE"] = "1"
        if args.reward_dump:
            environment["VINCICODER_REWARD_DUMP"] = "1"
        if args.svg_ssim:
            environment["VINCICODER_SVG_SSIM"] = "1"
        if args.geometry:
            environment["VINCICODER_3D_GEOMETRY"] = str(local_path(args.geometry))
        if args.structure_references:
            environment["VINCICODER_STRUCTURE_REFERENCES"] = str(
                local_path(args.structure_references)
            )
        if args.image_silhouette:
            environment["VINCICODER_3D_SILHOUETTE"] = "1"
        if args.swd_geometry:
            if not args.geometry:
                raise GateError("the swd term needs the geometry reference")
            environment["VINCICODER_3D_SWD"] = "1"
        if args.part_geometry:
            environment["VINCICODER_3D_PARTS"] = str(local_path(args.part_geometry))
        if args.train_seed:
            overrides["data.seed"] = args.train_seed
            overrides["worker.rollout.seed"] = args.train_seed
        if args.xlang_synergy is not None:
            environment["VINCICODER_XLANG_SYNERGY"] = str(args.xlang_synergy)
            environment["VINCICODER_VIRL_REWARD_FUNCTION"] = (
                str(ROOT / "tricoder/training/synergy.py") + ":compute_score"
            )
        if args.grad_conflict:
            environment["VINCICODER_GRAD_CONFLICT"] = "1"
            overrides["worker.actor.dynamic_batching"] = False
            overrides["trainer.max_steps"] = GRAD_CONFLICT_STEPS
    if args.reward_gpus > 1:
        # Pairs per scoring call only group work (8 per GPU); scores unchanged.
        overrides["worker.reward.num_gpus"] = args.reward_gpus
        overrides["worker.reward.reward_function_kwargs.batch_size"] = 32
    if args.pilot:
        overrides.update(
            {
                "trainer.max_steps": 1,
                "trainer.save_freq": 1,
                "trainer.experiment_name": "bounded_real_data_pilot_not_reproduction",
                "data.rollout_batch_size": prompts,
                "data.mini_rollout_batch_size": prompts,
                "worker.actor.global_batch_size": prompts,
            }
        )
    elif research:
        overrides["trainer.experiment_name"] = (
            "published_sft_virl_research_not_reproduction"
        )
    if native is not None:
        _native_research_unavailable()

        validate_extension_purpose("acceptance" if args.pilot else "research")
        payload = document(local_path(checkpoint_path.parent / "downloads.json"))
        expected_assets = asset_bindings(
            checkpoint_manifest,
            payload,
            binding["checkpoint_manifest_sha256"],
            binding["conversion_receipt_sha256"],
            sha256(local_path(args.render_worker)),
        )
        validate_assets(native, expected_assets)
        if (
            args.runtime not in ("gpu4", "gpu2")
            or environment["VINCICODER_RENDER_BACKEND"] != "sandbox"
            or relocation
            or getattr(args, "resume_root", None)
            or getattr(args, "resume_contract", None)
        ):
            raise GateError(
                "native VinciCoder research uses the pinned remote sandbox start; external resume needs its own native-sidecar contract"
            )
        overrides.update(native_overrides(native))
        overrides["trainer.experiment_name"] = (
            "tricoder_native_svg_research_not_reproduction"
        )
        if getattr(args, "native_short_restore", False):
            overrides["trainer.max_steps"] = 2
            environment["VINCICODER_NATIVE_RESEARCH_SHORT_RESTORE"] = "1"
        if native_phase is not None:
            overrides["trainer.max_steps"] = 2
            environment["VINCICODER_NATIVE_PHASE"] = native_phase
            if native_phase == "continue":
                _native_research_unavailable()

                external_path, external_sha, external_root = native_external
                identity = {
                    "source_sha256": source_sha256(),
                    "runtime": args.runtime,
                    "world_size": actor_gpus,
                    "optimizer": "adamw_bf16",
                }
                contract = load_contract(
                    local_path(external_path),
                    external_sha,
                    native.digest,
                    source_sha256(),
                    identity,
                )
                if (
                    contract["from_global_step"] != 1
                    or contract["to_global_step"] != 2
                    or not external_root.is_absolute()
                ):
                    raise GateError(
                        "the bounded native continuation is exactly GLOBAL 1 to 2"
                    )
                restored = verify_staged(
                    local_path(external_root, directory=True), contract
                )
                if output.resolve().is_relative_to(
                    restored.parent
                ) or restored.is_relative_to(output.resolve()):
                    raise GateError(
                        "native restored source and new checkpoint output must be disjoint"
                    )
                overrides["trainer.load_checkpoint_path"] = str(restored)
                environment.update(
                    VINCICODER_NATIVE_EXTERNAL_CONTRACT=str(local_path(external_path)),
                    VINCICODER_NATIVE_EXTERNAL_CONTRACT_SHA256=external_sha,
                )
        environment.update(
            VINCICODER_NATIVE_RESEARCH_CONFIG=json.dumps(
                native.to_dict(), sort_keys=True
            ),
            VINCICODER_NATIVE_RESEARCH_SHA256=native.digest,
            VINCICODER_NATIVE_RESEARCH_SHARDS=json.dumps(train_shards(native)),
        )
    resume = None
    resume_path = getattr(args, "resume_contract", None)
    resume_sha = getattr(args, "resume_contract_sha256", None)
    if bool(resume_path) != bool(resume_sha) or resume_path and not args.pilot:
        raise GateError(
            "native resume requires an externally pinned bounded-pilot contract"
        )
    if resume_path:
        from tricoder.training.resume import read_pinned, verify_staged

        resume = read_pinned(resume_path, resume_sha)
        restored = verify_staged(resume)
        if actor_gpus != resume["world_size"] or args.nnodes != 1:
            raise GateError(
                "native resume requires the exact original one-host actor world"
            )
        if output.resolve().is_relative_to(restored.parent) or restored.is_relative_to(
            output.resolve()
        ):
            raise GateError("resume source and new checkpoint output must be disjoint")
        overrides.update(
            {
                "trainer.load_checkpoint_path": str(restored),
                "trainer.max_steps": 2,
                "trainer.experiment_name": "native_restore_one_new_update_not_full_reproduction",
            }
        )
    staged_root = getattr(args, "resume_root", None)
    staged_step = getattr(args, "resume_step", None)
    if (staged_root is None) != (staged_step is None) or (
        staged_root is not None and (not research or resume_path)
    ):
        raise GateError(
            "research resume needs a staged root and step, never a pilot restore"
        )
    if staged_root is not None:
        from tricoder.training.evidence import checkpoint_names

        if (
            type(staged_step) is not int
            or staged_step < 1
            or not staged_root.is_absolute()
            or any(
                not (staged_root / name).is_file()
                for name in checkpoint_names(staged_step, actor_gpus)
            )
        ):
            raise GateError("staged research checkpoint differs from this actor world")
        if output.resolve().is_relative_to(
            staged_root.resolve()
        ) or staged_root.resolve().is_relative_to(output.resolve()):
            raise GateError("resume source and new checkpoint output must be disjoint")
        # Upstream silently starts fresh when this path is missing (checked above).
        overrides["trainer.load_checkpoint_path"] = str(
            staged_root / f"global_step_{staged_step}"
        )
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--easyr1",
        "config=" + str(config),
        *[f"{key}={value}" for key, value in overrides.items()],
    ]
    effective_hash = hashlib.sha256(
        json.dumps(
            {"recipe_sha256": binding["recipe_sha256"], "overrides": overrides},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    postpilot_binding = {
        **runtime_binding,
        **data_binding,
        "run_id": uuid4().hex,
        "effective_config_sha256": effective_hash,
        "render_backend": environment["VINCICODER_RENDER_BACKEND"],
        "sandbox_runtime_sha256": environment.get("VINCICODER_SANDBOX_RUNTIME_SHA256"),
        "sandbox_python_runtime_sha256": environment.get(
            "VINCICODER_SANDBOX_PYTHON_RUNTIME_SHA256"
        ),
        **research_labels,
    }
    if resume:
        if any(
            postpilot_binding.get(name) != expected
            for name, expected in {
                **resume["previous_binding"],
                **resume["previous_topology"],
            }.items()
        ):
            raise GateError(
                "native resume changed source data/model/recipe/scorer pins"
            )
        postpilot_binding["resume"] = resume
    environment["VINCICODER_VIRL_POSTPILOT_BINDINGS"] = json.dumps(
        postpilot_binding, sort_keys=True
    )
    plan = {
        "command": command,
        "upstream_entrypoint": "verl.trainer.main",
        "runtime": args.runtime,
        "pilot": args.pilot,
        "checkpoint_kind": checkpoint_manifest["kind"],
        **research_labels,
        "training_started": False,
        "training_reproduction_requested": not args.pilot and not published_sft,
        "research_experiment": research,
        "resumed_from_global_step": staged_step,
        "feasibility_measured_in_run": research,
        "training_reproduction_verified": False,
        "paper_rollout_batch": 256,
        "actual_rollout_batch": prompts,
        "samples_per_prompt": 8,
        "max_steps": (2 if resume else 1) if args.pilot else None,
        "upstream_drop_last": True,
        "upstream_epoch_tail_rows": 0 if args.pilot else RL_ROWS % 256,
        "full_gates_pending": pending,
        "missing_corpus_images": conversion["missing_images"],
        "actor_gpus": actor_gpus,
        "reward_gpus": args.reward_gpus,
        "required_cluster_gpus": actor_gpus + args.reward_gpus,
        "tensor_parallel_reconstruction_assumption": args.runtime == "gpu2"
        and args.tensor_parallel_size != 4,
        "gate_manifest": str(gate_path),
        "gate_manifest_sha256": sha256(gate_path),
        **binding,
        **token_report,
        "runtime_preflight_verified": False,
        "model_preflight_kind": preflight_kind,
        "grpo_update_verified": False,
        "postpilot_acceptance": "pending" if args.pilot else "not_requested",
        "postpilot_evidence_path": str(output.resolve() / "virl_pilot_acceptance.json"),
        "postpilot_bindings": postpilot_binding,
    }
    if relocation:
        plan["checkpoint_relocation_sha256"] = relocation.relocation_sha256
        plan["checkpoint_original_attestation_preserved"] = True
    if resume:
        plan.update(
            resume_contract_sha256=resume_sha,
            resume_requested=True,
            resumed_from_global_step=1,
            new_optimizer_updates=1,
            uninterrupted_continuation_parity_verified=False,
        )
    if native is not None:
        plan.update(
            native_research=True,
            native_config=native.to_dict(),
            native_config_sha256=native.digest,
            native_train_shards=train_shards(native),
            native_source_training_rows=10000,
            original_full_corpus_reproduction=False,
            training_reproduction_requested=False,
            max_steps=(
                2
                if args.pilot
                and (
                    getattr(args, "native_short_restore", False)
                    or native_phase is not None
                )
                else plan["max_steps"]
            ),
            native_short_restore=getattr(args, "native_short_restore", False),
            native_phase=native_phase,
            native_external_contract=(
                str(native_external[0]) if native_external[0] is not None else None
            ),
            native_external_contract_sha256=native_external[1],
            native_external_root=(
                str(native_external[2]) if native_external[2] is not None else None
            ),
            planned_scheduler_steps=2 if native_phase is not None else None,
            new_global_updates=(
                1
                if native_phase is not None
                else 2
                if getattr(args, "native_short_restore", False)
                else 1
            ),
            postpilot_evidence_path=str(output.resolve() / "native_acceptance.json"),
            upstream_epoch_tail_rows=0 if args.pilot else 10000 % 256,
        )
    return plan, environment


def install_reward_gpu_schema() -> None:
    """Bridge the vendored RewardConfig omission without editing third_party.

    WorkerConfig imports RewardConfig by name; install this before importing
    trainer.config or trainer.main. Ray carries this class by value to workers.
    Existing upstream fields are preserved.
    """
    module = importlib.import_module("verl.workers.reward.config")
    base = module.RewardConfig
    if "num_gpus" in {item.name for item in fields(base)}:
        return
    # Ray/cloudpickle must carry the added class by value: the unmodified
    # reward module on another node does not define it at import time.
    cls = make_dataclass(
        "ViRLRewardConfig",
        [("num_gpus", int, field(default=1))],
        bases=(base,),
        namespace={"__module__": "__main__"},
    )
    module.ViRLRewardConfig = cls
    module.RewardConfig = cls
    importlib.import_module("verl.workers.reward").RewardConfig = cls


SUPPLEMENT_KIND = "vincicoder_stage2_supplement"
# Single-task controls: train on one
# task family. The released ViRL shards are the 2D rows; supplement shards are
# stage2_<task>.parquet.
TASK_SUBSETS = {"2d": (), "3d": ("3d_text", "3d_image"), "fcb": ("r", "tikz", "python")}


def subset_shards(subset: str | None, base: list, supplement: list) -> list:
    """The training shards for --task-subset (None keeps every shard)."""
    if subset is None:
        return [*base, *supplement]
    keep = {f"stage2_{task}.parquet" for task in TASK_SUBSETS[subset]}
    return [
        *(base if subset == "2d" else []),
        *(s for s in supplement if Path(s).name in keep),
    ]


def subset_keep(keep: set | None, files: list) -> set | None:
    """The ViRL keep-list rows whose shard the --task-subset still trains
    (none for 3d or fcb, which drop the ViRL corpus)."""
    if keep is None:
        return None
    names = {Path(f).name for f in files}
    return {row for row in keep if row[0] in names}


def stage2_supplement(receipt_path: Path, image_dir: Path) -> tuple[dict, list[Path]]:
    """The stage-2 supplement (tricoder/data/stage2_supplement.py):
    its receipt and verified shards. Its archive extracts beside the corpus
    images, so its images resolve under data.image_dir."""
    receipt = document(receipt_path)
    if receipt.get("schema_version") != 1 or receipt.get("kind") != SUPPLEMENT_KIND:
        raise GateError("stage-2 supplement receipt kind/schema differs")
    root = image_dir.parent
    shards = [
        verified_file({"path": entry["output"], "sha256": entry["output_sha256"]}, root)
        for entry in receipt["shards"]
    ]
    return receipt, shards


def virl_keep(receipt: dict, root: Path) -> set[tuple[str, int]] | None:
    """The ViRL rows the RL mix keeps: the supplement
    receipt may pin "virl_keep": {path, sha256, rows}, a JSON list of kept
    source_row_ids ending in <shard>:<index>. None keeps every ViRL row."""
    entry = receipt.get("virl_keep")
    if entry is None:
        return None
    path = verified_file({"path": entry["path"], "sha256": entry["sha256"]}, root)
    rows = json.loads(path.read_text())
    keep = {
        (shard, int(index)) for shard, index in (r.rsplit(":", 2)[-2:] for r in rows)
    }
    if len(keep) != len(rows) or entry.get("rows") != len(keep):
        raise GateError("ViRL keep-list differs from its receipt row count")
    return keep


def install_system_prompts() -> None:
    """3D supplement rows carry their SFT system prompt in `answer`
    ({"reward": "3d", ..., "system": ...}); upstream builds only the user turn."""
    from tricoder.rewards.grpo_reward import THREE_D

    dataset = importlib.import_module("verl.utils.dataset").RLHFDataset
    if getattr(dataset, "_virl_system_installed", False):
        return
    original = dataset._build_messages

    def build_messages(self, example):
        messages = original(self, example)
        answer = example.get(getattr(self, "answer_key", "answer"))
        if isinstance(answer, str) and answer.startswith(THREE_D):
            system = json.loads(answer).get("system")
            if system:
                return [{"role": "system", "content": system}, *messages]
        return messages

    dataset._build_messages = build_messages
    dataset._virl_system_installed = True


def install_dataset_contract() -> None:
    """Keep mixed converter receipts/quarantine out of dataset discovery.

    Upstream guesses the format from the first directory entry. The converter
    directory contains images and JSON receipts as well as parquet shards.
    Use the receipt's explicit parquet inventory and reject prompt truncation.
    """
    module = importlib.import_module("verl.utils.dataset")
    if getattr(module, "_virl_contract_installed", False):
        return
    original_load = module.load_dataset
    original_init = module.RLHFDataset.__init__
    receipt_path = local_path(os.environ.get("VINCICODER_VIRL_CONVERSION_RECEIPT"))
    receipt = document(receipt_path)
    converted = local_path(receipt["output_dir"], directory=True)
    selected_shards = receipt["shards"]
    if os.environ.get("VINCICODER_NATIVE_RESEARCH_CONFIG") is not None:
        _native_research_unavailable()

        names = train_shards(native_environment())
        selected_shards = [
            shard for shard in selected_shards if shard["output"] in names
        ]
        if {shard["output"] for shard in selected_shards} != set(names):
            raise GateError(
                "native source adapter cannot find its exact reviewed train shards"
            )
    parquet_files = [
        str(
            verified_file(
                {"path": shard["output"], "sha256": shard["output_sha256"]}, converted
            )
        )
        for shard in selected_shards
    ]
    base, keep = {Path(f).name for f in parquet_files}, None
    supplement = os.environ.get("VINCICODER_STAGE2_SUPPLEMENT_RECEIPT")
    if supplement:
        image_dir = local_path(os.environ["VINCICODER_RL_IMAGE_DIR"], directory=True)
        stage, shards = stage2_supplement(local_path(supplement), image_dir)
        keep = virl_keep(stage, image_dir.parent)
        parquet_files = subset_shards(
            os.environ.get("VINCICODER_TASK_SUBSET"),
            parquet_files,
            [str(p) for p in shards],
        )
        keep = subset_keep(keep, parquet_files)
        install_system_prompts()

    def load_dataset(builder, *args, **kwargs):
        if kwargs.get("data_dir") and Path(kwargs["data_dir"]).resolve() == converted:
            kwargs.pop("data_dir")
            data = original_load("parquet", *args, data_files=parquet_files, **kwargs)
            if keep is None:
                return data
            data = data.filter(
                lambda shard, index: shard not in base or (shard, index) in keep,
                input_columns=["source_shard", "source_row_index"],
            )
            if sum(shard in base for shard in data["source_shard"]) != len(keep):
                raise GateError("ViRL keep-list names rows the corpus lacks")
            return data
        return original_load(builder, *args, **kwargs)

    def dataset_init(self, *args, **kwargs):
        kwargs["truncation"] = "error"
        return original_init(self, *args, **kwargs)

    module.load_dataset = load_dataset
    module.RLHFDataset.__init__ = dataset_init
    module._virl_contract_installed = True


def install_runner_checkpoint_directory() -> None:
    """Create global_step_N on the Runner node before upstream writes into it.

    Only FSDP ranks create the step directory. On a multi-node cluster the
    Runner may share its node with the reward GPU and host no rank, so upstream
    `torch.save(dataloader.pt)` would fail at the first save.
    """
    trainer = importlib.import_module("verl.trainer.ray_trainer").RayPPOTrainer
    if getattr(trainer, "_virl_runner_directory_installed", False):
        return
    original = trainer._save_checkpoint

    def _save_checkpoint(self):
        os.makedirs(
            os.path.join(
                self.config.trainer.save_checkpoint_path,
                f"global_step_{self.global_step}",
            ),
            exist_ok=True,
        )
        return original(self)

    trainer._save_checkpoint = _save_checkpoint
    trainer._virl_runner_directory_installed = True


GRAD_CONFLICT_STEPS = 3


def install_pilot_worker_contract(upstream) -> None:
    """Install in the actual Runner before Ray serializes worker classes.

    Driver-only instrumentation cannot observe actor/reward subprocesses. The
    evidence subclasses reinstall pinned hooks in every actual worker process;
    full training remains on the unchanged upstream classes.
    """
    if (
        os.environ.get("VINCICODER_NATIVE_RESEARCH_CONFIG") is not None
        or os.environ.get("VINCICODER_NATIVE_RESEARCH_SHA256") is not None
    ):
        _native_research_unavailable()

        upstream.FSDPWorker, upstream.BatchFunctionRewardManager = worker_classes()
        return
    if os.environ.get("VINCICODER_VIRL_PILOT") != "1":
        # Stage 2's per-task rollout sampling (no-op unless enabled).
        from tricoder.training.sampling import enabled, worker_class

        if enabled():
            upstream.FSDPWorker = worker_class()
        import tricoder.training.gradconflict as gradconflict

        if gradconflict.enabled():  # research diagnostic, never with sampling
            if enabled():
                raise GateError("grad conflict replaces the plain actor worker only")
            upstream.FSDPWorker = gradconflict.worker_class()
        return
    from tricoder.training.evidence import instrumented_worker_classes

    actor, reward = instrumented_worker_classes()
    upstream.FSDPWorker = actor
    upstream.BatchFunctionRewardManager = reward


def install_advantage_variant() -> None:
    """Stage-2 normalization ablations, in the Runner (no-op unless set)."""
    from tricoder.training.advantage import install

    install()


def install_grad_conflict() -> None:
    """Gradient-conflict diagnostic: tags rollouts with their group (no-op unless set);
    after install_advantage_variant, so it wraps whichever advantage is used."""
    from tricoder.training.gradconflict import install_runner

    install_runner()


def invoke_original_runner(original_runner, runner_module, instance, config):
    """Run the exact captured upstream code against this process's globals.

    Ray replaces the public Runner class with an ActorClass, so cloudpickle
    carries its original method by value with a detached globals snapshot.
    Installing worker contracts on an imported module cannot update that
    snapshot. Bind only the upstream inner method's globals to that module.
    Ray tracing wrappers keep their original globals, code and observers;
    rebuild their closure references to the rebound inner method.
    Never resolve module.Runner here: that alias is our remote wrapper.
    """
    seen = set()

    def rebind(original):
        if not isinstance(original, types.FunctionType):
            raise GateError("captured upstream Runner.run must be a Python function")
        if id(original) in seen or len(seen) >= 16:
            raise GateError("cyclic or excessive Runner observer wrapper chain")
        seen.add(id(original))
        wrapped = getattr(original, "__wrapped__", None)
        closure = original.__closure__
        namespace = runner_module.__dict__
        if wrapped is not None:
            inner = rebind(wrapped)
            cells, replaced = [], 0
            for cell in closure or ():
                try:
                    value = cell.cell_contents
                except ValueError:
                    cells.append(cell)
                    continue
                if value is wrapped:
                    cells.append(types.CellType(inner))
                    replaced += 1
                else:
                    cells.append(cell)
            if not replaced:
                raise GateError(
                    "Runner observer does not close over its wrapped method"
                )
            closure = tuple(cells)
            namespace = original.__globals__
        rebound = types.FunctionType(
            original.__code__,
            namespace,
            original.__name__,
            original.__defaults__,
            closure,
        )
        rebound.__kwdefaults__ = original.__kwdefaults__
        rebound.__qualname__ = original.__qualname__
        rebound.__annotations__ = original.__annotations__
        rebound.__dict__.update(original.__dict__)
        if wrapped is not None:
            rebound.__wrapped__ = inner
        return rebound

    return rebind(original_runner.run)(instance, config)


def execute_plan(args, plan: dict, environment: dict[str, str]) -> int:
    """All code below is lazy and is never reached by a preview or unit test."""
    for package in (
        "torch",
        "transformers",
        "ray",
        "omegaconf",
        "vllm",
        "flash_attn",
        "torchdata",
        "datasets",
    ):
        if importlib.util.find_spec(package) is None:
            raise GateError(f"EasyR1 runtime dependency missing: {package}")
    sys.path[:0] = [str(ROOT)]
    from tricoder.rewards.grpo_reward import preflight_renderer, reward_settings

    settings = renderer_settings_from_environment(environment)
    preflight_renderer(settings)
    # Read actual devices in an isolated child; the training image has no
    # nvidia-smi. The existing strict hardware/actor/reward gates still apply.
    names = discover_device_names()
    validate_hardware(
        args.runtime,
        pilot=args.pilot,
        machine=platform.machine(),
        names=names,
        resource_class=os.environ.get("THREE_DCODE_RESOURCE_CLASS", ""),
    )
    if len(names) < args.actor_gpus_per_node + (
        plan["reward_gpus"] if args.nnodes == 1 else 0
    ):
        raise GateError("insufficient separate actor/reward GPU resources")
    if args.nnodes > 1 and not os.environ.get("RAY_ADDRESS"):
        raise GateError(
            "multi-node EasyR1 requires an existing homogeneous Ray cluster address"
        )
    environment.update(
        {
            "VINCICODER_VIRL_RUNTIME": args.runtime,
            "VINCICODER_VIRL_PILOT": str(int(args.pilot)),
            "VINCICODER_VIRL_CLUSTER_GPUS": str(plan["required_cluster_gpus"]),
            "VINCICODER_VIRL_NNODES": str(args.nnodes),
            "VINCICODER_VIRL_ACTOR_GPUS_PER_NODE": str(args.actor_gpus_per_node),
            "THREE_DCODE_RESOURCE_CLASS": os.environ.get(
                "THREE_DCODE_RESOURCE_CLASS", ""
            ),
        }
    )
    code = subprocess.run(
        plan["command"],
        cwd=ROOT / "third_party/VinciCoder",
        env={**os.environ, **environment},
        check=False,
    ).returncode
    if code != 0 or not plan["pilot"]:
        return code
    path = Path(plan["postpilot_evidence_path"])
    if not path.is_file():
        print(
            json.dumps(
                {
                    "status": "pending",
                    "training_started": True,
                    "process_exit_code": code,
                    "grpo_update_verified": False,
                    "postpilot_evidence_path": str(path),
                }
            ),
            flush=True,
        )
        return 2
    try:
        if plan.get("native_research"):
            from tricoder.training.feedback.config import NativeConfig
            _native_research_unavailable()

            value = read_evidence(path, sha256(path))
            native_config = NativeConfig.load(plan["native_config"])
            if plan.get("native_phase") == "seed":
                validate_seed_acceptance(
                    value, native_config, plan["runtime"], source_sha256()
                )
            elif plan.get("native_phase") == "continue":
                _native_research_unavailable()

                contract = load_contract(
                    Path(plan["native_external_contract"]),
                    plan["native_external_contract_sha256"],
                    native_config.digest,
                    source_sha256(),
                    value["identity"],
                )
                name = (
                    f"global_step_{contract['from_global_step']}/native_acceptance.json"
                )
                parent = read_evidence(
                    Path(plan["native_external_root"]) / name,
                    file_pin(contract, name)["sha256"],
                )
                validate_fresh_acceptance(
                    value,
                    native_config,
                    plan["runtime"],
                    source_sha256(),
                    parent=parent,
                    publication_sha256=contract["publication_sha256"],
                )
            else:
                validate_acceptance(
                    value, native_config, plan["runtime"], source_sha256()
                )
        else:
            check_postpilot_evidence(plan, {"path": str(path), "sha256": sha256(path)})
    except (ValueError, KeyError, OSError) as error:
        print(
            json.dumps(
                {
                    "status": "failed",
                    "training_started": True,
                    "grpo_update_verified": False,
                    "reason": str(error),
                }
            ),
            flush=True,
        )
        return 2
    print(
        json.dumps(
            {
                "status": "passed",
                "training_started": True,
                "grpo_update_verified": True,
                "training_reproduction_verified": False,
                "postpilot_evidence_sha256": sha256(path),
            }
        ),
        flush=True,
    )
    return 0


def _node_preflight(environment: dict[str, str]) -> dict:
    """Check the actual Ray node, including its mounts and renderer infrastructure."""
    from tricoder.rewards.grpo_reward import preflight_renderer, reward_settings

    names = discover_device_names(node_inventory=True)
    validate_hardware(
        environment["VINCICODER_VIRL_RUNTIME"],
        pilot=environment["VINCICODER_VIRL_PILOT"] == "1",
        machine=platform.machine(),
        names=names,
        resource_class=environment["THREE_DCODE_RESOURCE_CLASS"],
    )
    for variable in (
        "VINCICODER_RL_TRAIN_FILES",
        "VINCICODER_RL_IMAGE_DIR",
        "VINCICODER_VIRL_CHECKPOINT",
        "VINCICODER_DINO_MODEL_PATH",
        "VINCICODER_RENDER_RUNTIME",
        "VINCICODER_RENDER_WORKER",
        "VINCICODER_BROWSER_ROOT",
        "VINCICODER_TEX_ROOT",
    ):
        if not Path(environment[variable]).exists():
            raise GateError(f"Ray node asset mount missing: {variable}")
    if environment.get("VINCICODER_RENDER_BACKEND") == "sandbox" and (
        not Path(environment["VINCICODER_SANDBOX_CLI"]).is_file()
        or sha256(Path(environment["VINCICODER_SANDBOX_CLI"]))
        != "f0dc618629e0f2c18a6b54b3347a5093785cb8becfd0e013574d6046b3e3cb5e"
    ):
        raise GateError("Ray node pinned native sandbox client missing or changed")
    _, report = preflight_renderer(renderer_settings_from_environment(environment))
    return {"device_names": names, "renderer": report}


def easyr1_main(argv: list[str]) -> int:
    # The outer entrypoint passed every source/data/recipe gate and rendered
    # infrastructure probes. This bootstrap only fixes the missing schema field
    # and invokes the actual upstream trainer, with no alternate trainer path.
    if "VINCICODER_VIRL_CLUSTER_GPUS" not in os.environ:
        raise GateError("internal EasyR1 bootstrap requires the gated outer launcher")
    sys.path[:0] = [
        str(ROOT / "third_party/VinciCoder"),
        str(ROOT),
    ]
    install_reward_gpu_schema()
    install_dataset_contract()
    import ray
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    env = {
        key: value
        for key, value in os.environ.items()
        if key.startswith("VINCICODER_")
        or key
        in (
            "PYTHONPATH",
            "HF_HUB_OFFLINE",
            "HF_DATASETS_OFFLINE",
            "MODELSCOPE_OFFLINE",
            "USE_MODELSCOPE_HUB",
            "HF_HUB_DISABLE_TELEMETRY",
            "PYTHONDONTWRITEBYTECODE",
            "THREE_DCODE_RESOURCE_CLASS",
            "VLLM_USE_V1",
            "VLLM_ENABLE_V1_MULTIPROCESSING",
        )
    }
    ray.init(address=os.environ.get("RAY_ADDRESS"), runtime_env={"env_vars": env})
    try:
        nodes = [
            node
            for node in ray.nodes()
            if node["Alive"] and node["Resources"].get("GPU", 0) > 0
        ]
        total = sum(node["Resources"].get("GPU", 0) for node in nodes)
        per_node = int(os.environ["VINCICODER_VIRL_ACTOR_GPUS_PER_NODE"])
        required = int(os.environ["VINCICODER_VIRL_CLUSTER_GPUS"])
        if (
            total < required
            or ray.available_resources().get("GPU", 0) < required
            or sum(node["Resources"].get("GPU", 0) >= per_node for node in nodes)
            < int(os.environ["VINCICODER_VIRL_NNODES"])
        ):
            raise GateError(
                "Ray cluster cannot reserve actor placement groups plus the separate reward GPU"
            )
        probe = ray.remote(num_cpus=1)(_node_preflight)
        tasks = [
            probe.options(
                scheduling_strategy=NodeAffinitySchedulingStrategy(
                    node["NodeID"], soft=False
                )
            ).remote(env)
            for node in nodes
        ]
        ray.get(tasks)
        # Import only after all nodes pass; upstream main sees initialized Ray.
        sys.argv = ["verl.trainer.main", *argv]
        upstream = importlib.import_module("verl.trainer.main")
        # Capture before replacing the module's remote actor. Resolving Runner
        # from that module inside the wrapper would resolve back to this wrapper.
        original_runner = upstream.Runner.__ray_metadata__.modified_class

        @ray.remote(num_cpus=1)
        class ViRLRunner:
            def run(self, config):
                # Install on the actual Runner node, where the dataloader is
                # constructed. Driver-only monkeypatches do not cross Ray.
                install_dataset_contract()
                install_runner_checkpoint_directory()
                runner_module = importlib.import_module("verl.trainer.main")
                # Before the pilot recorder, which wraps the compute_advantage
                # it finds (acceptance 855ec59a lost its trajectory otherwise).
                install_advantage_variant()
                install_grad_conflict()
                install_pilot_worker_contract(runner_module)
                return invoke_original_runner(
                    original_runner, runner_module, self, config
                )

        # The tracker, dataloader state and the post-pilot receipt are written
        # by the Runner; keep it on the driver's node, where the launcher and
        # the multi-node publication watcher read them.
        driver = ray.get_runtime_context().get_node_id()
        runner_node = next(
            (node for node in nodes if node["NodeID"] == driver), nodes[0]
        )
        upstream.Runner = ViRLRunner.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(
                runner_node["NodeID"], soft=False
            )
        )
        upstream.main()
    finally:
        ray.shutdown()
    return 0


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    try:
        plan, environment = build_plan(args)
        print(json.dumps(plan, indent=2), flush=True)
        if args.execute:
            return execute_plan(args, plan, environment)
        return 0
    except (ValueError, RuntimeError, KeyError, OSError) as error:
        print(
            json.dumps(
                {"status": "blocked", "training_started": False, "reason": str(error)}
            ),
            flush=True,
        )
        return 2


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--easyr1":
        raise SystemExit(easyr1_main(sys.argv[2:]))
    raise SystemExit(main())
