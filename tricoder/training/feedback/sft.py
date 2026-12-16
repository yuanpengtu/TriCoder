"""Manifest-opted, replay-verified feedback history with final-target SFT only.

This module never executes a generated program or reads benchmark references.
The producer supplies isolated candidate renders and permitted ORIGINAL model
inputs. The ordinary one-turn training record/recipe remains unchanged. A new
manifest, processor inventory and source approval are still launch gates.
"""

import hashlib
import json
import os
import stat
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from tricoder.data.schema import (
    Message,
    MessageRole,
    NormalizedExample,
    sample_identifier,
    Split,
    Task,
)
from tricoder.training.feedback.visual_feedback import MAX_IMAGE_BYTES, VIEWS

from .config import canonical, pin
from .processor import feedback, image_bytes

PREPROCESSING_VERSION = "tricoder_feedback_sft_v1"
MAX_CONTRACT_BYTES = 1024 * 1024
MAX_HISTORY_IMAGES = 64
MAX_HISTORY_BYTES = 256 * 1024 * 1024
SUPERVISION = "final_complete_target_only"


def _sha(value):
    return hashlib.sha256(value).hexdigest()


def contract_path(sample_id):
    return f"native_feedback/{pin(sample_id)}/contract.json"


def _path(sample_id, revision, name):
    return f"native_feedback/{pin(sample_id)}/round{revision:02d}/{name}"


def _domain(record):
    if record.task in (Task.IMAGE_TO_3D,):
        return "blender"
    if record.task in (
        Task.TWO_D_DIRECT,
        Task.TWO_D_REFINEMENT,
        Task.TWO_D_MULTI_TURN,
    ) and record.target_language in ("svg", "xml"):
        return "svg"
    raise ValueError(
        "Feedback SFT admits permitted-image SVG or canonical image-to-Blender only"
    )


def _admitted(record):
    if (
        record.split not in (Split.TRAIN, Split.VALIDATION)
        or record.official_test
        or record.exclusion_reason
    ):
        raise ValueError("Feedback SFT cannot read official, test or excluded targets")
    if not record.target_code or len(record.target_code.encode()) > MAX_CONTRACT_BYTES:
        raise ValueError("A bounded complete reviewed SFT target is required")
    if (
        not record.messages
        or record.messages[-1].role is not MessageRole.ASSISTANT
        or record.messages[-1].image_paths
        or record.messages[-1].text != record.target_code
    ):
        raise ValueError("Only the final complete teacher code may be supervised")


def _prefix(messages):
    roles = [message.role for message in messages]
    if roles not in ([MessageRole.USER], [MessageRole.SYSTEM, MessageRole.USER]):
        raise ValueError(
            "Feedback SFT retains one original user turn and optional system"
        )
    if len(messages) == 2 and messages[0].image_paths:
        raise ValueError(
            "Only the original user turn may contain permitted input images"
        )


@dataclass(frozen=True)
class RenderedDraft:
    text: str
    code_sha256: str
    renderer_sha256: str
    status: str
    renders: Mapping[str, bytes]

    def __post_init__(self):
        if (
            not isinstance(self.text, str)
            or not self.text
            or len(self.text.encode()) > MAX_CONTRACT_BYTES
            or _sha(self.text.encode()) != pin(self.code_sha256)
        ):
            raise ValueError("Candidate text must match its immutable render identity")
        pin(self.renderer_sha256)
        if not isinstance(self.renders, Mapping) or any(
            not isinstance(view, str)
            or not isinstance(data, bytes)
            or not data
            or len(data) > MAX_IMAGE_BYTES
            for view, data in self.renders.items()
        ):
            raise ValueError("Candidate renders must be bounded immutable bytes")
        object.__setattr__(self, "renders", MappingProxyType(dict(self.renders)))


@dataclass(frozen=True)
class FeedbackSFTMaterialization:
    record: NormalizedExample
    files: Mapping[str, bytes]


def _history(prefix, target_sha, domain, mode, renderer, rounds):
    return _sha(
        canonical(
            {
                "original_messages": [message.to_dict() for message in prefix],
                "target_sha256": target_sha,
                "domain": domain,
                "mode": mode,
                "renderer_sha256": renderer,
                "rounds": rounds,
                "supervision": SUPERVISION,
                "preprocessing_version": PREPROCESSING_VERSION,
            }
        )
    )


def build_feedback_sft_record(base, inputs, drafts, *, mode, renderer_sha256):
    """Return a content-addressed train bundle; upload/materialization is external.

    ``inputs`` must be the images already in the original policy input, not
    scorer-side references. ``drafts`` come from the actual isolated renderer;
    infrastructure failures are never converted into learner observations.
    """
    _admitted(base)
    if base.preprocessing_version == PREPROCESSING_VERSION or len(
        base.messages
    ) not in (2, 3):
        raise ValueError("Build feedback from an unchanged single-turn source record")
    prefix = base.messages[:-1]
    _prefix(prefix)
    domain = _domain(base)
    views = ("image",) if domain == "svg" else VIEWS
    renderer = pin(renderer_sha256)
    if (
        not isinstance(inputs, dict)
        or list(inputs) != list(views)
        or len(base.image_paths) != len(views)
    ):
        raise ValueError("Exact original permitted image/view order is required")
    for path, view in zip(base.image_paths, views):
        if _sha(inputs[view]) != base.content_hashes.get("image_sha256:" + path):
            raise ValueError("Original SFT image identity changed")
    if (
        not isinstance(drafts, (list, tuple))
        or not 1 <= len(drafts) <= 7
        or any(not isinstance(draft, RenderedDraft) for draft in drafts)
    ):
        raise ValueError(
            "One to seven complete generated draft/feedback rounds are required"
        )
    values, history = [], []
    for draft in drafts:
        if draft.renderer_sha256 != renderer:
            raise ValueError("Feedback draft came from a different renderer")
        value = feedback(
            inputs,
            dict(draft.renders),
            domain=domain,
            code_sha256=draft.code_sha256,
            status=draft.status,
            mode=mode,
        )
        values.append(value)
        history.append(
            {
                "draft_sha256": draft.code_sha256,
                "status": draft.status,
                "renders": {view: _sha(data) for view, data in draft.renders.items()},
            }
        )
    history_sha = _history(
        prefix, base.content_hashes["target_sha256"], domain, mode, renderer, history
    )
    variant = f"{base.target_variant}:native-feedback:{mode}:{history_sha}"
    task = Task.TWO_D_MULTI_TURN if domain == "svg" else Task.IMAGE_TO_3D
    sample_id = sample_identifier(
        base.source, base.source_revision, base.source_record_id, task, variant
    )
    files, messages, rounds = {}, list(prefix), []
    hashes = dict(base.content_hashes)
    for revision, (draft, value) in enumerate(zip(drafts, values)):
        render_entries, observation_entries = [], []
        for view, data in draft.renders.items():
            path = _path(sample_id, revision, f"render-{view}.image")
            files[path] = data
            render_entries.append({"view": view, "path": path, "sha256": _sha(data)})
        for index, image in enumerate(value["images"]):
            path = _path(sample_id, revision, f"observation{index:02d}.png")
            data = image_bytes(image)
            files[path] = data
            hashes["image_sha256:" + path] = _sha(data)
            observation_entries.append({"path": path, "sha256": _sha(data)})
        messages.extend(
            (
                Message(MessageRole.ASSISTANT, draft.text),
                Message(
                    MessageRole.USER,
                    value["text"],
                    tuple(entry["path"] for entry in observation_entries),
                ),
            )
        )
        rounds.append(
            {
                "draft_sha256": draft.code_sha256,
                "status": draft.status,
                "renders": render_entries,
                "observation_images": observation_entries,
                "feedback_record": value["record"],
            }
        )
    messages.append(base.messages[-1])
    payload = {
        "schema_version": 1,
        "preprocessing_version": PREPROCESSING_VERSION,
        "supervision": SUPERVISION,
        "sample_id": sample_id,
        "base_target_variant": base.target_variant,
        "source": base.source,
        "source_revision": base.source_revision,
        "source_record_id": base.source_record_id,
        "target_sha256": base.content_hashes["target_sha256"],
        "domain": domain,
        "mode": mode,
        "renderer_sha256": renderer,
        "original_message_count": len(prefix),
        "history_sha256": history_sha,
        "rounds": rounds,
    }
    encoded = canonical(payload)
    if (
        len(encoded) > MAX_CONTRACT_BYTES
        or sum(len(data) for data in files.values()) > MAX_HISTORY_BYTES
        or sum(len(message.image_paths) for message in messages) > MAX_HISTORY_IMAGES
    ):
        raise ValueError(
            "Complete SFT feedback history exceeds its byte/image capacity; never truncate"
        )
    files[contract_path(sample_id)] = encoded
    hashes["feedback_contract_sha256"] = _sha(encoded)
    hashes["feedback_renderer_sha256"] = renderer
    record = replace(
        base,
        sample_id=sample_id,
        task=task,
        target_variant=variant,
        preprocessing_version=PREPROCESSING_VERSION,
        messages=tuple(messages),
        content_hashes=hashes,
        processor_revision=None,
        token_counts=None,
    )
    return FeedbackSFTMaterialization(record, MappingProxyType(files))


def _bounded(root, relative, expected_sha, limit):
    """Reject symlinks/special files and recheck the exact read descriptor."""
    pin(expected_sha)
    if not isinstance(relative, str) or not relative or "\x00" in relative:
        raise ValueError("A canonical relative SFT asset path is required")
    candidate = Path(relative)
    if (
        candidate.is_absolute()
        or ".." in candidate.parts
        or candidate.as_posix() != relative
    ):
        raise ValueError("Feedback SFT asset path escapes its data root")
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Feedback SFT requires a regular data root")
    path = root
    for component in candidate.parts:
        path = path / component
        if path.is_symlink():
            raise ValueError("Feedback SFT assets cannot contain symlinks")
    try:
        fd = os.open(
            path,
            os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
        )
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= limit:
                raise ValueError(
                    "Feedback SFT asset is absent, special or exceeds its capacity"
                )
            data = stream.read(limit + 1)
            after = os.fstat(stream.fileno())
            if (
                len(data) != before.st_size
                or len(data) > limit
                or (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                or _sha(data) != expected_sha
            ):
                raise ValueError("Feedback SFT asset identity changed")
            return data
    except OSError as error:
        raise ValueError("Feedback SFT asset is unavailable") from error


def _object(value, fields):
    if not isinstance(value, dict) or set(value) != set(fields):
        raise ValueError("Feedback SFT provenance has unknown or missing fields")
    return value


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Feedback SFT provenance contains duplicate JSON keys")
        result[key] = value
    return result


def validate_feedback_sft_record(
    record: NormalizedExample, data_root: Path
) -> dict[str, object]:
    """Replay every observation before the production dataloader/processor reads it."""
    _admitted(record)
    if record.preprocessing_version != PREPROCESSING_VERSION:
        raise ValueError("Feedback SFT requires an explicit versioned manifest opt-in")
    encoded = _bounded(
        data_root,
        contract_path(record.sample_id),
        record.content_hashes.get("feedback_contract_sha256"),
        MAX_CONTRACT_BYTES,
    )
    try:
        payload = json.loads(encoded, object_pairs_hook=_unique)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("Feedback SFT provenance is not valid UTF-8 JSON") from error
    _object(
        payload,
        {
            "schema_version",
            "preprocessing_version",
            "supervision",
            "sample_id",
            "base_target_variant",
            "source",
            "source_revision",
            "source_record_id",
            "target_sha256",
            "domain",
            "mode",
            "renderer_sha256",
            "original_message_count",
            "history_sha256",
            "rounds",
        },
    )
    domain = _domain(record)
    for name, expected in (
        ("sample_id", record.sample_id),
        ("source", record.source),
        ("source_revision", record.source_revision),
        ("source_record_id", record.source_record_id),
        ("target_sha256", record.content_hashes["target_sha256"]),
        ("domain", domain),
        ("preprocessing_version", PREPROCESSING_VERSION),
        ("supervision", SUPERVISION),
    ):
        if payload[name] != expected:
            raise ValueError("Feedback SFT provenance does not bind to this exact row")
    if (
        type(payload["schema_version"]) is not int
        or payload["schema_version"] != 1
        or type(payload["original_message_count"]) is not int
        or payload["original_message_count"] not in (1, 2)
    ):
        raise ValueError("Unsupported feedback SFT provenance version/prefix")
    rounds = payload["rounds"]
    if not isinstance(rounds, list) or not 1 <= len(rounds) <= 7:
        raise ValueError("Complete SFT feedback rounds are required")
    prefix_count = payload["original_message_count"]
    if len(record.messages) != prefix_count + 2 * len(rounds) + 1:
        raise ValueError("Every complete draft requires its intervening observation")
    prefix = record.messages[:prefix_count]
    _prefix(prefix)
    views = ("image",) if domain == "svg" else VIEWS
    original_paths = tuple(path for message in prefix for path in message.image_paths)
    if (
        len(original_paths) != len(views)
        or len(record.image_paths) > MAX_HISTORY_IMAGES
    ):
        raise ValueError("Original permitted views or complete image capacity changed")
    renderer = pin(payload["renderer_sha256"])
    if renderer != record.content_hashes.get("feedback_renderer_sha256"):
        raise ValueError("Feedback renderer identity changed")
    inputs = {
        view: _bounded(
            data_root,
            path,
            record.content_hashes.get("image_sha256:" + path),
            MAX_IMAGE_BYTES,
        )
        for view, path in zip(views, original_paths)
    }
    history, total_bytes = [], 0
    for revision, item in enumerate(rounds):
        _object(
            item,
            {
                "draft_sha256",
                "status",
                "renders",
                "observation_images",
                "feedback_record",
            },
        )
        draft, observation = record.messages[
            prefix_count + 2 * revision : prefix_count + 2 * revision + 2
        ]
        if (
            draft.role is not MessageRole.ASSISTANT
            or draft.image_paths
            or observation.role is not MessageRole.USER
            or not draft.text
            or len(draft.text.encode()) > MAX_CONTRACT_BYTES
            or _sha(draft.text.encode()) != pin(item["draft_sha256"])
        ):
            raise ValueError(
                "Complete SFT draft/observation roles or candidate identity changed"
            )
        if not isinstance(item["renders"], list) or not isinstance(
            item["observation_images"], list
        ):
            raise ValueError("Ordered candidate/observation assets are required")
        renders = {}
        for entry in item["renders"]:
            _object(entry, {"view", "path", "sha256"})
            view = entry["view"]
            if (
                not isinstance(view, str)
                or view not in views
                or view in renders
                or entry["path"]
                != _path(record.sample_id, revision, f"render-{view}.image")
            ):
                raise ValueError("Candidate render view/path identity changed")
            renders[view] = _bounded(
                data_root, entry["path"], entry["sha256"], MAX_IMAGE_BYTES
            )
            total_bytes += len(renders[view])
        expected = feedback(
            inputs,
            renders,
            domain=domain,
            code_sha256=item["draft_sha256"],
            status=item["status"],
            mode=payload["mode"],
        )
        if (
            observation.text != expected["text"]
            or item["feedback_record"] != expected["record"]
            or len(item["observation_images"]) != len(expected["images"])
        ):
            raise ValueError(
                "SFT observations are not the exact replayed candidate feedback"
            )
        paths = []
        for index, (entry, image) in enumerate(
            zip(item["observation_images"], expected["images"])
        ):
            _object(entry, {"path", "sha256"})
            path = _path(record.sample_id, revision, f"observation{index:02d}.png")
            if (
                entry["path"] != path
                or record.content_hashes.get("image_sha256:" + path) != entry["sha256"]
            ):
                raise ValueError("SFT observation image order/provenance changed")
            data = _bounded(data_root, path, entry["sha256"], MAX_IMAGE_BYTES)
            if data != image_bytes(image):
                raise ValueError("SFT feedback image differs from its exact replay")
            total_bytes += len(data)
            paths.append(path)
        if observation.image_paths != tuple(paths):
            raise ValueError("SFT observation image history changed")
        history.append(
            {
                "draft_sha256": item["draft_sha256"],
                "status": item["status"],
                "renders": {view: _sha(data) for view, data in renders.items()},
            }
        )
    history_sha = _history(
        prefix,
        record.content_hashes["target_sha256"],
        domain,
        payload["mode"],
        renderer,
        history,
    )
    variant = f"{payload['base_target_variant']}:native-feedback:{payload['mode']}:{history_sha}"
    if (
        total_bytes > MAX_HISTORY_BYTES
        or history_sha != payload["history_sha256"]
        or record.target_variant != variant
        or sample_identifier(
            record.source,
            record.source_revision,
            record.source_record_id,
            record.task,
            variant,
        )
        != record.sample_id
    ):
        raise ValueError("SFT history identity/capacity does not match its manifest")
    return {
        "domain": domain,
        "rounds": len(rounds),
        "supervision": SUPERVISION,
        "history_sha256": history_sha,
        "contract_sha256": _sha(encoded),
        "images": len(record.image_paths),
    }
