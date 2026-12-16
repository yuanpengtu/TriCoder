"""Portable byte provenance for an independently attested original-SFT HF export.

The relocation document is not a new consolidation attestation. Original JSON
and model/DCP files stay unchanged; only explicit in-memory path fields move.
Both the relocation SHA and original attested-manifest SHA must come from the
caller's reviewed bindings, not from this document itself. Every load hashes
all declared HF payload and DCP bytes, including .metadata. No weights or pickle
are loaded, no files are discovered recursively, and no network calls occur.

Consumer integration: load_relocated_export(...).manifest is the checkpoint
view. After verified_file has checked an evidence pin, resolve only its receipt
and parity via bundle.evidence_document(path); retain all existing checkpoint
and optimizer gates. All other documents use the consumer's normal reader.
Gate checkpoint_manifest_sha256 remains bundle.original_attested_sha256, never
a hash of the relocated view. Historical receipt commands/contracts stay intact.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

BASE_ID: str = "Qwen/Qwen3-VL-8B-Instruct"
BASE_REVISION: str = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
KIND: str = "original_sft_hf_export_relocation"
MAX_JSON_BYTES: int = 8 * 1024**2
MAX_FILES: int = 2048
MAX_FILE_BYTES: int = 256 * 1024**3
DOCUMENTS: tuple[str, ...] = (
    "attested_manifest",
    "export_manifest",
    "consolidation_parity",
    "training_receipt",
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


def _sha(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("explicit lowercase SHA256 required")
    return value


def _integer(value: object, name: str, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(name + " must be an integral bounded count, not bool")
    return value


def _relative(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\\" in value
        or any(ord(c) < 32 for c in value)
        or PurePosixPath(value).is_absolute()
        or any(part in ("", ".", "..") for part in value.split("/"))
    ):
        raise ValueError("canonical relative path without traversal required")
    return value


def _absolute(value: object) -> Path:
    if not isinstance(value, (str, Path)):
        raise ValueError("explicit absolute path required")
    raw = str(value)
    path = Path(raw)
    if (
        not path.is_absolute()
        or "\\" in raw
        or any(part in ("", ".", "..") for part in raw.split("/")[1:])
        or any(ord(c) < 32 for c in raw)
    ):
        raise ValueError("canonical absolute path required")
    return path


def _regular(path: Path, *, directory: bool = False) -> Path:
    path = _absolute(path)
    if any(parent.is_symlink() for parent in (path, *path.parents)):
        raise ValueError("symlinks are forbidden in relocation paths")
    mode = path.stat().st_mode
    if not (stat.S_ISDIR(mode) if directory else stat.S_ISREG(mode)):
        raise ValueError("regular local file/directory required")
    return path


def _json(payload: bytes) -> dict:
    if len(payload) > MAX_JSON_BYTES:
        raise ValueError("JSON exceeds bounded budget")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON field")
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError("nonfinite JSON: " + value)

    result = json.loads(payload, object_pairs_hook=unique, parse_constant=nonfinite)
    if not isinstance(result, dict):
        raise ValueError("JSON object required")
    return result


def _read(path: Path, expected: str) -> dict:
    path = _regular(path)
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError("JSON exceeds bounded budget")
    with path.open("rb") as stream:
        payload = stream.read(MAX_JSON_BYTES + 1)
    if hashlib.sha256(payload).hexdigest() != _sha(expected):
        raise ValueError("original evidence SHA differs: " + str(path))
    return _json(payload)


def _hash_file(path: Path, entry: dict) -> None:
    path = _regular(path)
    size = _integer(entry.get("bytes"), "file bytes")
    if size > MAX_FILE_BYTES or path.stat().st_size != size:
        raise ValueError("declared file size differs")
    expected = _sha(entry.get("sha256"))
    # Open without following the leaf even if it changes after the lstat check.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size != size:
            raise ValueError("file changed before hashing")
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
        after = os.fstat(stream.fileno())
    current = path.stat()

    def identity(value):
        return (
            value.st_dev,
            value.st_ino,
            value.st_size,
            value.st_mtime_ns,
            value.st_ctime_ns,
        )

    if identity(before) != identity(after) or identity(after) != identity(current):
        raise ValueError("file changed during hashing")
    if digest.hexdigest() != expected:
        raise ValueError("declared payload SHA differs: " + str(path))


def _pin_entry(path: str, entry: dict) -> dict:
    size = _integer(entry.get("bytes"), "file bytes")
    if size > MAX_FILE_BYTES:
        raise ValueError("file exceeds bounded budget")
    return {"path": _relative(path), "sha256": _sha(entry.get("sha256")), "bytes": size}


def _positive(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _receipt(receipt: dict, manifest: dict, *, pilot: bool) -> None:
    native = manifest.get("kind") == "native_research_sft"
    if native != (receipt.get("status") == "PASS"):
        raise ValueError("SFT export kind and training receipt schema differ")
    if native:
        # Native schema: bind it here; the consumer's check_checkpoint then
        # re-validates the pinned native manifest, trainer state and DCP pins.
        _native_export_unavailable()

        publication = receipt_publication(receipt, pilot=pilot)
        if (
            manifest.get("native_publication")
            != {
                key: publication[key]
                for key in ("prefix", "marker_sha256", "manifest_sha256", "global_step")
            }
            or manifest.get("full_research_epoch_completed")
            is not receipt["full_research_epoch_completed"]
            or any(manifest.get(label) is not False for label in RESEARCH_LABELS)
        ):
            raise ValueError("native export binding/labels differ from its receipt")
        return
    if (
        receipt.get("status") != "passed"
        or receipt.get("training_started") is not True
        or (receipt.get("model_id"), receipt.get("model_revision"))
        != (BASE_ID, BASE_REVISION)
        or receipt.get("checkpoint") != manifest["source_checkpoint"]
        or receipt.get("runtime") not in ("local", "gpu4", "gpu2")
    ):
        raise ValueError("completed original SFT receipt provenance differs")
    step = _integer(receipt.get("global_step"), "receipt global_step")
    if (
        type(receipt.get("pilot")) is not bool
        or type(receipt.get("full_epoch_reproduction")) is not bool
    ):
        raise ValueError("receipt training scope must be explicit booleans")
    if receipt["full_epoch_reproduction"] != manifest.get("full_epoch_reproduction"):
        raise ValueError("export scope differs from original receipt")
    if not pilot and (receipt["pilot"] or not receipt["full_epoch_reproduction"]):
        raise ValueError("production requires completed full original SFT epoch")
    losses = [row["loss"] for row in receipt.get("log_history", []) if "loss" in row]
    if not losses or any(
        type(loss) not in (int, float) or not math.isfinite(loss) for loss in losses
    ):
        raise ValueError("measured finite SFT losses required")
    reports = receipt.get("optimizer_delta_reports")
    if not isinstance(reports, list) or not reports:
        raise ValueError("original optimizer reports required")
    for report in reports:
        updates = [
            update
            for update in report.get("updates", [])
            if update.get("step") == step and type(update.get("step")) is int
        ]
        if not any(
            update.get("learning_rates")
            and all(_positive(rate) for rate in update["learning_rates"])
            and any(
                type(sample.get("changed_elements")) is int
                and sample["changed_elements"] > 0
                and _positive(sample.get("max_abs_delta"))
                for sample in update.get("local_samples", [])
            )
            for update in updates
        ):
            raise ValueError(
                "each original rank needs a nonzero positive-LR update at the receipt step"
            )


def _lineage(documents: dict, *, pilot: bool) -> None:
    manifest = documents["attested_manifest"]
    export = documents["export_manifest"]
    parity = documents["consolidation_parity"]
    receipt = documents["training_receipt"]
    if (
        type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
        or manifest.get("kind") not in ("original_sft", "native_research_sft")
        or (manifest.get("model_id"), manifest.get("model_revision"))
        != (BASE_ID, BASE_REVISION)
        or manifest.get("exported_from_sharded_checkpoint") is not True
    ):
        raise ValueError("attested original 8B SFT HF export required")
    count = _integer(manifest.get("parameter_count"), "parameter_count")
    if not 7_000_000_000 <= count <= 9_000_000_000:
        raise ValueError("exact 8B model class required")
    checkpoint = _absolute(manifest.get("checkpoint"))
    source = _absolute(manifest.get("source_checkpoint"))
    if checkpoint.is_relative_to(source) or source.is_relative_to(checkpoint):
        raise ValueError("HF export and source checkpoint roots must be disjoint")
    if {
        key: value for key, value in manifest.items() if key != "consolidation_parity"
    } != export:
        raise ValueError(
            "attested manifest differs from independently pinned export manifest"
        )
    if (
        type(parity.get("schema_version")) is not int
        or parity["schema_version"] != 1
        or parity.get("status") != "passed"
        or parity.get("all_tensors_bitwise_equal") is not True
        or parity.get("checkpoint") != str(checkpoint)
        or parity.get("source_checkpoint") != str(source)
        or parity.get("training_receipt") != manifest.get("training_receipt")
    ):
        raise ValueError("unchanged independent consolidation attestation differs")
    tensors = parity.get("tensors")
    if not isinstance(tensors, list) or not tensors or len(tensors) > 10000:
        raise ValueError("bounded original full tensor inventory required")
    if _integer(parity.get("tensor_count"), "tensor_count") != len(tensors):
        raise ValueError("tensor inventory count differs")
    names, elements = set(), 0
    for tensor in tensors:
        name, shape = tensor.get("name"), tensor.get("shape")
        if (
            not isinstance(name, str)
            or not name
            or name in names
            or not isinstance(shape, list)
        ):
            raise ValueError("duplicate/malformed tensor inventory")
        names.add(name)
        product = math.prod(_integer(dim, "tensor dimension") for dim in shape)
        if _integer(tensor.get("elements"), "tensor elements") != product:
            raise ValueError("tensor shape/elements differ")
        if tensor.get("dtype") not in {
            "torch.float32",
            "torch.bfloat16",
            "torch.float16",
        }:
            raise ValueError("unsupported original tensor dtype")
        elements += product
    if (
        _integer(parity.get("parameter_elements"), "parameter_elements") != count
        or elements != count
    ):
        raise ValueError(
            "complete tensor inventory does not match manifest parameter count"
        )
    _receipt(receipt, manifest, pilot=pilot)


def _inventory(documents: dict, locations: dict) -> list[dict]:
    manifest, parity = documents["attested_manifest"], documents["consolidation_parity"]
    payload = manifest.get("files")
    shards = parity.get("source_shards")
    if (
        not isinstance(payload, list)
        or not payload
        or not isinstance(shards, list)
        or len(shards) < 2
    ):
        raise ValueError("complete HF payload and source DCP pins required")
    if len(payload) + len(shards) > MAX_FILES:
        raise ValueError("file inventory exceeds bounded budget")
    result, names = [], set()
    for entry in payload:
        name = _relative(entry.get("path"))
        if "/" in name:
            raise ValueError("this reviewed export requires flat HF payload names")
        if name in names or name in {
            "checkpoint_manifest.json",
            "checkpoint_manifest.attested.json",
            "consolidation_parity.json",
        }:
            raise ValueError("duplicate/reserved HF payload name")
        names.add(name)
        result.append(
            {
                "role": "hf_payload",
                **_pin_entry(locations["checkpoint"] + "/" + name, entry),
            }
        )
    for required in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
    ):
        if required not in names:
            raise ValueError("HF processor/config payload missing")
    if not {"model.safetensors", "model.safetensors.index.json"} & names:
        raise ValueError("actual HF safetensors payload required")
    dcp = _absolute(manifest["source_checkpoint"]) / "pytorch_model_fsdp_0"
    shard_names = set()
    for entry in shards:
        original = _absolute(entry.get("path"))
        if original.parent != dcp or not (
            original.name == ".metadata"
            or re.fullmatch(r"__\d+_\d+\.distcp", original.name)
        ):
            raise ValueError("source DCP pin escapes exact model-shard directory")
        if original.name in shard_names:
            raise ValueError("duplicate source DCP pin")
        shard_names.add(original.name)
        result.append(
            {
                "role": "source_dcp",
                **_pin_entry(
                    locations["source_checkpoint"]
                    + "/pytorch_model_fsdp_0/"
                    + original.name,
                    entry,
                ),
            }
        )
    if ".metadata" not in shard_names or not any(
        name.endswith(".distcp") for name in shard_names
    ):
        raise ValueError("source DCP metadata and model shards required")
    return result


def _locations(value: dict) -> dict:
    if not isinstance(value, dict) or set(value) != {"checkpoint", "source_checkpoint"}:
        raise ValueError("exact checkpoint/source locations required")
    result = {key: _relative(path) for key, path in value.items()}
    left, right = (
        PurePosixPath(result[key]) for key in ("checkpoint", "source_checkpoint")
    )
    if left.is_relative_to(right) or right.is_relative_to(left):
        raise ValueError("relocated checkpoint roots must be disjoint")
    return result


def _payload_config(checkpoint: Path, payload: list[dict]) -> None:
    entries = {entry["path"]: entry for entry in payload}
    config = _read(checkpoint / "config.json", entries["config.json"]["sha256"])
    text = config.get("text_config", {})
    if config.get("model_type") != "qwen3_vl" or (
        text.get("hidden_size"),
        text.get("num_hidden_layers"),
    ) != (4096, 36):
        raise ValueError("HF config must remain original Qwen3-VL-8B")
    if "model.safetensors.index.json" in entries:
        index = _read(
            checkpoint / "model.safetensors.index.json",
            entries["model.safetensors.index.json"]["sha256"],
        )
        weights = index.get("weight_map")
        if (
            not isinstance(weights, dict)
            or not weights
            or not set(weights.values()).issubset(entries)
        ):
            raise ValueError("incomplete HF weight-shard inventory")


def _exact_directory(path: Path, names: set[str]) -> None:
    # Only explicit model/checkpoint directories, never repository traversal.
    observed = set()
    for child in _regular(path, directory=True).iterdir():
        _regular(child)
        observed.add(child.name)
        if len(observed) > MAX_FILES:
            raise ValueError("model directory exceeds bounded inventory")
    if observed != names:
        raise ValueError("model directory contains missing or undeclared files")


def _original_documents(path: Path, expected: str, *, pilot: bool) -> tuple[dict, dict]:
    manifest = _read(path, expected)
    checkpoint = _absolute(manifest.get("checkpoint"))
    if _regular(path).parent != checkpoint:
        raise ValueError("attested manifest must belong to its declared export root")
    receipt_entry, parity_entry = (
        manifest["training_receipt"],
        manifest["consolidation_parity"],
    )
    parity_path = _absolute(parity_entry["path"])
    if parity_path != checkpoint / "consolidation_parity.json":
        raise ValueError("parity must belong to the original export")
    parity = _read(parity_path, parity_entry["sha256"])
    export_path = checkpoint / "checkpoint_manifest.json"
    receipt_path = _absolute(receipt_entry["path"])
    documents = {
        "attested_manifest": manifest,
        "export_manifest": _read(export_path, parity["export_manifest_sha256"]),
        "consolidation_parity": parity,
        "training_receipt": _read(receipt_path, receipt_entry["sha256"]),
    }
    _lineage(documents, pilot=pilot)
    pins = {
        "attested_manifest": {
            "path": str(path),
            "sha256": _sha(expected),
            "bytes": path.stat().st_size,
        },
        "export_manifest": {
            "path": str(export_path),
            "sha256": parity["export_manifest_sha256"],
            "bytes": export_path.stat().st_size,
        },
        "consolidation_parity": {
            "path": str(parity_path),
            "sha256": parity_entry["sha256"],
            "bytes": parity_path.stat().st_size,
        },
        "training_receipt": {
            "path": str(receipt_path),
            "sha256": receipt_entry["sha256"],
            "bytes": receipt_path.stat().st_size,
        },
    }
    return documents, pins


def build_relocation_manifest(
    attested_manifest: Path, expected_attested_sha256: str
) -> dict:
    """Freeze a fixed portable layout after full local proof/payload byte checks.

    Return JSON data; no copies, uploads, or host writes. Copy declared files
    byte-for-byte into the returned relative paths and externally pin this JSON.
    """
    path = _regular(Path(attested_manifest))
    documents, pins = _original_documents(path, expected_attested_sha256, pilot=True)
    locations = {"checkpoint": "hf", "source_checkpoint": "source/checkpoint"}
    files = _inventory(documents, locations)
    manifest = documents["attested_manifest"]
    for entry in files:
        if entry["role"] == "hf_payload":
            original = _absolute(manifest["checkpoint"]) / entry["path"].removeprefix(
                "hf/"
            )
        else:
            original = _absolute(manifest["source_checkpoint"]) / entry[
                "path"
            ].removeprefix("source/checkpoint/")
        _hash_file(original, entry)
    _payload_config(_absolute(manifest["checkpoint"]), manifest["files"])
    _exact_directory(
        _absolute(manifest["checkpoint"]),
        {entry["path"] for entry in manifest["files"]}
        | {path.name, "checkpoint_manifest.json", "consolidation_parity.json"},
    )
    _exact_directory(
        _absolute(manifest["source_checkpoint"]) / "pytorch_model_fsdp_0",
        {
            Path(entry["path"]).name
            for entry in documents["consolidation_parity"]["source_shards"]
        },
    )
    names = {
        "attested_manifest": "hf/checkpoint_manifest.attested.json",
        "export_manifest": "hf/checkpoint_manifest.json",
        "consolidation_parity": "hf/consolidation_parity.json",
        "training_receipt": "evidence/sft_receipt.json",
    }
    return {
        "schema_version": 1,
        "kind": KIND,
        "original_attested_sha256": _sha(expected_attested_sha256),
        "locations": locations,
        "documents": {key: _pin_entry(names[key], pins[key]) for key in DOCUMENTS},
        "files": files,
    }


@dataclass(frozen=True)
class RelocatedExport:
    """Verified bytes plus path-only views, not a new tensor-parity result."""

    root: Path
    relocation_sha256: str
    original_attested_sha256: str
    _documents: dict
    _pins: dict
    _locations: dict

    def _views(self) -> dict:
        result = copy.deepcopy(self._documents)
        manifest, parity, receipt = (
            result[key]
            for key in ("attested_manifest", "consolidation_parity", "training_receipt")
        )
        checkpoint = str(self.root / self._locations["checkpoint"])
        source = str(self.root / self._locations["source_checkpoint"])
        entry = {
            **manifest["training_receipt"],
            "path": str(self.root / self._pins["training_receipt"]["path"]),
        }
        for value in (manifest, result["export_manifest"], parity):
            value.update(
                checkpoint=checkpoint,
                source_checkpoint=source,
                training_receipt=copy.deepcopy(entry),
            )
        manifest["consolidation_parity"]["path"] = str(
            self.root / self._pins["consolidation_parity"]["path"]
        )
        receipt["checkpoint"] = source
        for entry in parity["source_shards"]:
            entry["path"] = str(
                Path(source) / "pytorch_model_fsdp_0" / Path(entry["path"]).name
            )
        return result

    @property
    def manifest(self) -> dict:
        return self._views()["attested_manifest"]

    def evidence_document(self, path: Path) -> dict:
        """Read/recheck exact unchanged evidence, then relocate declared fields.

        Only receipt/parity paths are accepted. This is not a general document
        reader and must not be used to bypass the consumer's verified_file.
        """
        path = _regular(Path(path))
        for name in ("training_receipt", "consolidation_parity"):
            pin = self._pins[name]
            if path == self.root / pin["path"]:
                raw = _read(path, pin["sha256"])
                if raw != self._documents[name]:
                    raise ValueError("original evidence changed after relocation load")
                return self._views()[name]
        raise ValueError("path is not declared unchanged export evidence")


def load_relocated_export(
    relocation_manifest: Path,
    expected_relocation_sha256: str,
    *,
    expected_attested_sha256: str,
    pilot: bool,
) -> RelocatedExport:
    """Require externally bound original proof and fully verified mirror bytes."""
    if type(pilot) is not bool:
        raise ValueError("pilot must be an explicit bool")
    path = _regular(Path(relocation_manifest))
    data = _read(path, expected_relocation_sha256)
    if (
        set(data)
        != {
            "schema_version",
            "kind",
            "original_attested_sha256",
            "locations",
            "documents",
            "files",
        }
        or type(data.get("schema_version")) is not int
        or data["schema_version"] != 1
        or data.get("kind") != KIND
        or data.get("original_attested_sha256") != _sha(expected_attested_sha256)
    ):
        raise ValueError(
            "exact relocation schema and externally pinned original proof required"
        )
    root = _regular(path.parent, directory=True)
    locations = _locations(data["locations"])
    pins = data["documents"]
    if not isinstance(pins, dict) or set(pins) != set(DOCUMENTS):
        raise ValueError("four unchanged original evidence documents required")
    documents, names = {}, {path.name}
    for key in DOCUMENTS:
        entry = pins[key]
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256", "bytes"}:
            raise ValueError("exact evidence pin fields required")
        relative = _relative(entry["path"])
        if relative in names:
            raise ValueError("duplicate evidence path")
        names.add(relative)
        _hash_file(root / relative, entry)
        documents[key] = _read(root / relative, entry["sha256"])
    if pins["attested_manifest"]["sha256"] != expected_attested_sha256:
        raise ValueError("original attested manifest pin differs")
    original = documents["attested_manifest"]
    parity = documents["consolidation_parity"]
    if (
        pins["training_receipt"]["sha256"] != original["training_receipt"]["sha256"]
        or pins["consolidation_parity"]["sha256"]
        != original["consolidation_parity"]["sha256"]
        or pins["export_manifest"]["sha256"] != parity["export_manifest_sha256"]
    ):
        raise ValueError("transport evidence does not bind original proof chain")
    _lineage(documents, pilot=pilot)
    expected_files = _inventory(documents, locations)
    if not isinstance(data["files"], list) or len(data["files"]) > MAX_FILES:
        raise ValueError("bounded transport payload inventory required")
    for entry in data["files"]:
        if not isinstance(entry, dict) or set(entry) != {
            "role",
            "path",
            "sha256",
            "bytes",
        }:
            raise ValueError("exact transport payload pin fields required")
        _pin_entry(entry["path"], entry)
    if data["files"] != expected_files:
        raise ValueError(
            "transport file inventory differs from unchanged original proof"
        )
    for entry in expected_files:
        if entry["path"] in names:
            raise ValueError("payload/evidence paths collide")
        names.add(entry["path"])
        _hash_file(root / entry["path"], entry)
    _payload_config(root / locations["checkpoint"], original["files"])
    hf_names = {entry["path"] for entry in original["files"]}
    hf_names.update(
        Path(entry["path"]).name
        for entry in pins.values()
        if Path(entry["path"]).parent == Path(locations["checkpoint"])
    )
    _exact_directory(root / locations["checkpoint"], hf_names)
    _exact_directory(
        root / locations["source_checkpoint"] / "pytorch_model_fsdp_0",
        {Path(entry["path"]).name for entry in parity["source_shards"]},
    )
    _regular(root / locations["checkpoint"], directory=True)
    _regular(root / locations["source_checkpoint"], directory=True)
    if original["kind"] == "native_research_sft":
        # Full native chain over the bytes hashed above, not only the receipt.
        _native_export_unavailable()

        if not {NATIVE_MANIFEST, NATIVE_TRAINER_STATE} <= hf_names:
            raise ValueError("native export must carry its published manifest/state")
        checkpoint_root = root / locations["checkpoint"]
        source_root = root / locations["source_checkpoint"]
        validate_native_sft_receipt(
            documents["training_receipt"],
            (checkpoint_root / NATIVE_MANIFEST).read_bytes(),
            (checkpoint_root / NATIVE_TRAINER_STATE).read_bytes(),
            [
                {
                    **entry,
                    "path": str(
                        source_root / "pytorch_model_fsdp_0" / Path(entry["path"]).name
                    ),
                }
                for entry in parity["source_shards"]
            ],
            source_root,
            pilot=pilot,
        )
    return RelocatedExport(
        root,
        _sha(expected_relocation_sha256),
        _sha(expected_attested_sha256),
        copy.deepcopy(documents),
        copy.deepcopy(pins),
        locations,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    freeze = subcommands.add_parser(
        "freeze", help="fully verify original bytes; print portable JSON, no copies"
    )
    freeze.add_argument("--attested-manifest", type=Path, required=True)
    freeze.add_argument("--attested-sha256", required=True)
    verify = subcommands.add_parser(
        "verify", help="fully verify mirror; print relocated in-memory manifest"
    )
    verify.add_argument("--relocation-manifest", type=Path, required=True)
    verify.add_argument("--relocation-sha256", required=True)
    verify.add_argument("--attested-sha256", required=True)
    verify.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.command == "freeze":
        result = build_relocation_manifest(args.attested_manifest, args.attested_sha256)
    else:
        result = load_relocated_export(
            args.relocation_manifest,
            args.relocation_sha256,
            expected_attested_sha256=args.attested_sha256,
            pilot=args.pilot,
        ).manifest
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
