"""Streaming training-manifest and processor-inventory validation contracts."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Sequence

from tricoder.data.audit import audit_examples, AuditReport
from tricoder.data.schema import NormalizedExample, Split, Task, TokenCounts


_SHA256 = re.compile(r"[0-9a-f]{64}")
_EVIDENCE_KINDS = {
    "isolated_execution_alignment",
    "content_hash_matched_validated_artifact",
}
_IMAGE_HASH_PREFIX = "image_sha256:"
_NORMALIZED_FIELDS = {
    "schema_version",
    "sample_id",
    "source",
    "source_revision",
    "source_record_id",
    "task",
    "split",
    "messages",
    "image_paths",
    "target_code",
    "target_language",
    "target_variant",
    "group_id",
    "factory_id",
    "seed",
    "preprocessing_version",
    "processor_revision",
    "token_counts",
    "content_hashes",
    "official_test",
    "exclusion_reason",
}
_MANIFEST_ENTRY_FIELDS = {
    "record",
    "reference_render_sha256s",
    "three_d_evidence",
}
_ATTESTATION_FIELDS = (
    "isolation_profile_id",
    "isolation_profile_revision",
    "isolation_profile_sha256",
    "network_access_effective",
    "credential_access_effective",
    "wall_time_limit_seconds_effective",
    "cpu_time_limit_seconds_effective",
    "memory_limit_bytes_effective",
    "process_count_limit_effective",
    "output_bytes_limit_effective",
)


class ManifestContractError(ValueError):
    """A manifest, processor inventory, or row evidence violates its contract."""


def canonical_json_sha256(value: Mapping[str, object]) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _require_sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ManifestContractError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _require_nonempty_string(value: object, name: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or "\x00" in value
    ):
        raise ManifestContractError(f"{name} must be a non-empty trimmed string")
    return value


def _require_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ManifestContractError(f"{name} must be a positive integer")
    return value


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ManifestContractError(f"{name} must be an object with string keys")
    return value


@dataclass(frozen=True)
class IsolationControls:
    network_access: str
    credential_access: str
    wall_time_seconds: int
    cpu_time_seconds: int
    memory_bytes: int
    max_processes: int
    max_output_bytes: int

    def to_dict(self) -> dict[str, object]:
        return {
            "network_access": self.network_access,
            "credential_access": self.credential_access,
            "wall_time_seconds": self.wall_time_seconds,
            "cpu_time_seconds": self.cpu_time_seconds,
            "memory_bytes": self.memory_bytes,
            "max_processes": self.max_processes,
            "max_output_bytes": self.max_output_bytes,
        }

    def validate(self) -> None:
        if self.network_access != "denied":
            raise ManifestContractError("isolation profile must deny network access")
        if self.credential_access != "denied":
            raise ManifestContractError("isolation profile must deny credential access")
        for name, value in (
            ("wall_time_seconds", self.wall_time_seconds),
            ("cpu_time_seconds", self.cpu_time_seconds),
            ("memory_bytes", self.memory_bytes),
            ("max_processes", self.max_processes),
            ("max_output_bytes", self.max_output_bytes),
        ):
            _require_positive_int(value, f"isolation controls.{name}")

    @classmethod
    def from_dict(cls, value: object) -> IsolationControls:
        raw = _mapping(value, "isolation controls")
        expected = {
            "network_access",
            "credential_access",
            "wall_time_seconds",
            "cpu_time_seconds",
            "memory_bytes",
            "max_processes",
            "max_output_bytes",
        }
        if set(raw) != expected:
            raise ManifestContractError(
                "isolation control fields are incomplete or unknown"
            )
        return cls(
            network_access=_require_nonempty_string(
                raw["network_access"], "network access"
            ),
            credential_access=_require_nonempty_string(
                raw["credential_access"], "credential access"
            ),
            wall_time_seconds=_require_positive_int(
                raw["wall_time_seconds"], "wall time"
            ),
            cpu_time_seconds=_require_positive_int(raw["cpu_time_seconds"], "CPU time"),
            memory_bytes=_require_positive_int(raw["memory_bytes"], "memory limit"),
            max_processes=_require_positive_int(
                raw["max_processes"], "process-count limit"
            ),
            max_output_bytes=_require_positive_int(
                raw["max_output_bytes"], "output-byte limit"
            ),
        )


@dataclass(frozen=True)
class ApprovedIsolationProfile:
    profile_id: str
    revision: str
    controls: IsolationControls
    approved: bool
    immutable: bool
    sha256: str

    @classmethod
    def create(
        cls,
        profile_id: str,
        revision: str,
        controls: IsolationControls,
        *,
        approved: bool = True,
        immutable: bool = True,
    ) -> ApprovedIsolationProfile:
        provisional = cls(
            profile_id=profile_id,
            revision=revision,
            controls=controls,
            approved=approved,
            immutable=immutable,
            sha256="0" * 64,
        )
        return cls(
            profile_id=profile_id,
            revision=revision,
            controls=controls,
            approved=approved,
            immutable=immutable,
            sha256=canonical_json_sha256(provisional.canonical_payload()),
        )

    def canonical_payload(self) -> dict[str, object]:
        return {
            "profile_id": self.profile_id,
            "revision": self.revision,
            "approved": self.approved,
            "immutable": self.immutable,
            "controls": self.controls.to_dict(),
        }

    def to_dict(self) -> dict[str, object]:
        return {**self.canonical_payload(), "sha256": self.sha256}

    @classmethod
    def from_dict(cls, value: object) -> ApprovedIsolationProfile:
        raw = _mapping(value, "approved isolation profile")
        if set(raw) != {
            "profile_id",
            "revision",
            "controls",
            "approved",
            "immutable",
            "sha256",
        }:
            raise ManifestContractError(
                "isolation profile fields are incomplete or unknown"
            )
        if not isinstance(raw["approved"], bool) or not isinstance(
            raw["immutable"], bool
        ):
            raise ManifestContractError(
                "isolation profile approval/immutability must be boolean"
            )
        return cls(
            profile_id=_require_nonempty_string(
                raw["profile_id"], "isolation profile ID"
            ),
            revision=_require_nonempty_string(
                raw["revision"], "isolation profile revision"
            ),
            controls=IsolationControls.from_dict(raw["controls"]),
            approved=raw["approved"],
            immutable=raw["immutable"],
            sha256=_require_sha256(raw["sha256"], "isolation profile SHA-256"),
        )

    def validate(self, expected_sha256: str) -> None:
        _require_nonempty_string(self.profile_id, "isolation profile ID")
        _require_nonempty_string(self.revision, "isolation profile revision")
        _require_sha256(self.sha256, "isolation profile SHA-256")
        _require_sha256(expected_sha256, "pinned isolation profile SHA-256")
        if not self.approved or not self.immutable:
            raise ManifestContractError(
                "isolation profile must be approved and immutable"
            )
        self.controls.validate()
        computed = canonical_json_sha256(self.canonical_payload())
        if computed != self.sha256 or self.sha256 != expected_sha256:
            raise ManifestContractError(
                "isolation profile digest differs from its trusted pin"
            )


@dataclass(frozen=True)
class ControlAttestation:
    isolation_profile_id: str
    isolation_profile_revision: str
    isolation_profile_sha256: str
    network_access_effective: str
    credential_access_effective: str
    wall_time_limit_seconds_effective: int
    cpu_time_limit_seconds_effective: int
    memory_limit_bytes_effective: int
    process_count_limit_effective: int
    output_bytes_limit_effective: int

    def to_payload(self) -> dict[str, object]:
        return {
            "isolation_profile_id": self.isolation_profile_id,
            "isolation_profile_revision": self.isolation_profile_revision,
            "isolation_profile_sha256": self.isolation_profile_sha256,
            "network_access_effective": self.network_access_effective,
            "credential_access_effective": self.credential_access_effective,
            "wall_time_limit_seconds_effective": self.wall_time_limit_seconds_effective,
            "cpu_time_limit_seconds_effective": self.cpu_time_limit_seconds_effective,
            "memory_limit_bytes_effective": self.memory_limit_bytes_effective,
            "process_count_limit_effective": self.process_count_limit_effective,
            "output_bytes_limit_effective": self.output_bytes_limit_effective,
        }

    def sha256(self) -> str:
        return canonical_json_sha256(self.to_payload())

    @classmethod
    def for_profile(
        cls,
        profile: ApprovedIsolationProfile,
        *,
        network_access_effective: str = "denied",
        credential_access_effective: str = "denied",
        wall_time_limit_seconds_effective: int | None = None,
        cpu_time_limit_seconds_effective: int | None = None,
        memory_limit_bytes_effective: int | None = None,
        process_count_limit_effective: int | None = None,
        output_bytes_limit_effective: int | None = None,
    ) -> ControlAttestation:
        controls = profile.controls
        return cls(
            isolation_profile_id=profile.profile_id,
            isolation_profile_revision=profile.revision,
            isolation_profile_sha256=profile.sha256,
            network_access_effective=network_access_effective,
            credential_access_effective=credential_access_effective,
            wall_time_limit_seconds_effective=(
                controls.wall_time_seconds
                if wall_time_limit_seconds_effective is None
                else wall_time_limit_seconds_effective
            ),
            cpu_time_limit_seconds_effective=(
                controls.cpu_time_seconds
                if cpu_time_limit_seconds_effective is None
                else cpu_time_limit_seconds_effective
            ),
            memory_limit_bytes_effective=(
                controls.memory_bytes
                if memory_limit_bytes_effective is None
                else memory_limit_bytes_effective
            ),
            process_count_limit_effective=(
                controls.max_processes
                if process_count_limit_effective is None
                else process_count_limit_effective
            ),
            output_bytes_limit_effective=(
                controls.max_output_bytes
                if output_bytes_limit_effective is None
                else output_bytes_limit_effective
            ),
        )

    @classmethod
    def from_dict(cls, value: object) -> ControlAttestation:
        raw = _mapping(value, "control attestation")
        if set(raw) != set(_ATTESTATION_FIELDS):
            raise ManifestContractError(
                "control attestation fields are incomplete or unknown"
            )
        for name in (
            "isolation_profile_id",
            "isolation_profile_revision",
            "network_access_effective",
            "credential_access_effective",
        ):
            _require_nonempty_string(raw[name], f"control attestation.{name}")
        _require_sha256(raw["isolation_profile_sha256"], "attested profile SHA-256")
        return cls(
            isolation_profile_id=str(raw["isolation_profile_id"]),
            isolation_profile_revision=str(raw["isolation_profile_revision"]),
            isolation_profile_sha256=str(raw["isolation_profile_sha256"]),
            network_access_effective=str(raw["network_access_effective"]),
            credential_access_effective=str(raw["credential_access_effective"]),
            wall_time_limit_seconds_effective=_require_positive_int(
                raw["wall_time_limit_seconds_effective"], "attested wall-time limit"
            ),
            cpu_time_limit_seconds_effective=_require_positive_int(
                raw["cpu_time_limit_seconds_effective"], "attested CPU-time limit"
            ),
            memory_limit_bytes_effective=_require_positive_int(
                raw["memory_limit_bytes_effective"], "attested memory limit"
            ),
            process_count_limit_effective=_require_positive_int(
                raw["process_count_limit_effective"], "attested process-count limit"
            ),
            output_bytes_limit_effective=_require_positive_int(
                raw["output_bytes_limit_effective"], "attested output-byte limit"
            ),
        )


@dataclass(frozen=True)
class ThreeDRowEvidence:
    sample_id: str
    source_revision: str
    target_sha256: str
    reference_render_sha256s: tuple[str, ...]
    evidence_kind: str
    execution_environment_revision: str
    isolation_profile_id: str
    isolation_profile_revision: str
    isolation_profile_sha256: str
    isolation_control_attestation_sha256: str
    control_attestation: ControlAttestation
    evidence_sha256: str

    @classmethod
    def create(
        cls,
        *,
        sample_id: str,
        source_revision: str,
        target_sha256: str,
        reference_render_sha256s: Sequence[str],
        evidence_kind: str,
        execution_environment_revision: str,
        profile: ApprovedIsolationProfile,
        attestation: ControlAttestation,
    ) -> ThreeDRowEvidence:
        provisional = cls(
            sample_id=sample_id,
            source_revision=source_revision,
            target_sha256=target_sha256,
            reference_render_sha256s=tuple(reference_render_sha256s),
            evidence_kind=evidence_kind,
            execution_environment_revision=execution_environment_revision,
            isolation_profile_id=profile.profile_id,
            isolation_profile_revision=profile.revision,
            isolation_profile_sha256=profile.sha256,
            isolation_control_attestation_sha256=attestation.sha256(),
            control_attestation=attestation,
            evidence_sha256="0" * 64,
        )
        return cls(
            sample_id=provisional.sample_id,
            source_revision=provisional.source_revision,
            target_sha256=provisional.target_sha256,
            reference_render_sha256s=provisional.reference_render_sha256s,
            evidence_kind=provisional.evidence_kind,
            execution_environment_revision=provisional.execution_environment_revision,
            isolation_profile_id=provisional.isolation_profile_id,
            isolation_profile_revision=provisional.isolation_profile_revision,
            isolation_profile_sha256=provisional.isolation_profile_sha256,
            isolation_control_attestation_sha256=provisional.isolation_control_attestation_sha256,
            control_attestation=provisional.control_attestation,
            evidence_sha256=canonical_json_sha256(provisional.canonical_payload()),
        )

    def canonical_payload(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "source_revision": self.source_revision,
            "target_sha256": self.target_sha256,
            "reference_render_sha256s": list(self.reference_render_sha256s),
            "evidence_kind": self.evidence_kind,
            "execution_environment_revision": self.execution_environment_revision,
            "isolation_profile_id": self.isolation_profile_id,
            "isolation_profile_revision": self.isolation_profile_revision,
            "isolation_profile_sha256": self.isolation_profile_sha256,
            "isolation_control_attestation_sha256": self.isolation_control_attestation_sha256,
            "control_attestation": self.control_attestation.to_payload(),
        }

    def to_dict(self) -> dict[str, object]:
        return {**self.canonical_payload(), "evidence_sha256": self.evidence_sha256}

    @classmethod
    def from_dict(cls, value: object) -> ThreeDRowEvidence:
        raw = _mapping(value, "3D row evidence")
        expected_fields = {
            "sample_id",
            "source_revision",
            "target_sha256",
            "reference_render_sha256s",
            "evidence_kind",
            "execution_environment_revision",
            "isolation_profile_id",
            "isolation_profile_revision",
            "isolation_profile_sha256",
            "isolation_control_attestation_sha256",
            "control_attestation",
            "evidence_sha256",
        }
        if set(raw) != expected_fields:
            raise ManifestContractError("3D evidence fields are incomplete or unknown")
        reference_hashes = raw["reference_render_sha256s"]
        if not isinstance(reference_hashes, list):
            raise ManifestContractError("reference_render_sha256s must be a list")
        attestation = ControlAttestation.from_dict(raw["control_attestation"])
        return cls(
            sample_id=_require_nonempty_string(raw["sample_id"], "evidence sample_id"),
            source_revision=_require_nonempty_string(
                raw["source_revision"], "evidence source_revision"
            ),
            target_sha256=_require_sha256(
                raw["target_sha256"], "evidence target_sha256"
            ),
            reference_render_sha256s=tuple(
                _require_sha256(item, "reference render SHA-256")
                for item in reference_hashes
            ),
            evidence_kind=_require_nonempty_string(
                raw["evidence_kind"], "evidence_kind"
            ),
            execution_environment_revision=_require_nonempty_string(
                raw["execution_environment_revision"], "execution environment revision"
            ),
            isolation_profile_id=_require_nonempty_string(
                raw["isolation_profile_id"], "evidence isolation profile ID"
            ),
            isolation_profile_revision=_require_nonempty_string(
                raw["isolation_profile_revision"], "evidence isolation profile revision"
            ),
            isolation_profile_sha256=_require_sha256(
                raw["isolation_profile_sha256"], "evidence isolation profile SHA-256"
            ),
            isolation_control_attestation_sha256=_require_sha256(
                raw["isolation_control_attestation_sha256"],
                "control attestation SHA-256",
            ),
            control_attestation=attestation,
            evidence_sha256=_require_sha256(raw["evidence_sha256"], "evidence SHA-256"),
        )


def validate_three_d_row_evidence(
    record: NormalizedExample,
    reference_render_sha256s: Sequence[str],
    evidence: ThreeDRowEvidence | None,
    *,
    approved_profile: ApprovedIsolationProfile | None,
    expected_profile_sha256: str | None,
) -> None:
    if record.split not in (Split.TRAIN, Split.VALIDATION) or record.task not in (
        Task.TEXT_TO_3D,
        Task.IMAGE_TO_3D,
    ):
        return
    if evidence is None:
        raise ManifestContractError(
            f"retained 3D row {record.sample_id} has no execution/alignment evidence"
        )
    if approved_profile is None or expected_profile_sha256 is None:
        raise ManifestContractError(
            "trusted approved isolation profile pin is unresolved"
        )
    approved_profile.validate(expected_profile_sha256)
    if evidence.evidence_kind not in _EVIDENCE_KINDS:
        raise ManifestContractError("unsupported 3D evidence kind")
    if not evidence.execution_environment_revision:
        raise ManifestContractError("3D evidence requires an environment revision")
    if evidence.sample_id != record.sample_id:
        raise ManifestContractError("3D evidence sample_id does not bind to the row")
    if evidence.source_revision != record.source_revision:
        raise ManifestContractError(
            "3D evidence source revision does not bind to the row"
        )
    if evidence.target_sha256 != record.content_hashes.get("target_sha256"):
        raise ManifestContractError("3D evidence target hash does not bind to the row")
    if (
        not reference_render_sha256s
        or tuple(reference_render_sha256s) != evidence.reference_render_sha256s
    ):
        raise ManifestContractError(
            "3D evidence reference-render hashes do not bind to the row"
        )
    if evidence.isolation_profile_id != approved_profile.profile_id:
        raise ManifestContractError(
            "3D evidence isolation profile ID differs from its pin"
        )
    if evidence.isolation_profile_revision != approved_profile.revision:
        raise ManifestContractError(
            "3D evidence isolation profile revision differs from its pin"
        )
    if evidence.isolation_profile_sha256 != expected_profile_sha256:
        raise ManifestContractError(
            "3D evidence isolation profile digest differs from its pin"
        )
    if canonical_json_sha256(evidence.canonical_payload()) != evidence.evidence_sha256:
        raise ManifestContractError("3D evidence record digest is stale")

    attestation = evidence.control_attestation
    if attestation.sha256() != evidence.isolation_control_attestation_sha256:
        raise ManifestContractError("control attestation digest is stale")
    if (
        attestation.isolation_profile_id != approved_profile.profile_id
        or attestation.isolation_profile_revision != approved_profile.revision
        or attestation.isolation_profile_sha256 != expected_profile_sha256
    ):
        raise ManifestContractError(
            "control attestation does not bind the pinned profile"
        )
    if attestation.network_access_effective != "denied":
        raise ManifestContractError("effective network access must be denied")
    if attestation.credential_access_effective != "denied":
        raise ManifestContractError("effective credential access must be denied")
    effective_limits = (
        attestation.wall_time_limit_seconds_effective,
        attestation.cpu_time_limit_seconds_effective,
        attestation.memory_limit_bytes_effective,
        attestation.process_count_limit_effective,
        attestation.output_bytes_limit_effective,
    )
    for name, effective in zip(
        (
            "wall-time",
            "CPU-time",
            "memory",
            "process-count",
            "output-byte",
        ),
        effective_limits,
    ):
        _require_positive_int(effective, f"effective {name} limit")
    profile_limits = (
        approved_profile.controls.wall_time_seconds,
        approved_profile.controls.cpu_time_seconds,
        approved_profile.controls.memory_bytes,
        approved_profile.controls.max_processes,
        approved_profile.controls.max_output_bytes,
    )
    if any(
        effective > maximum
        for effective, maximum in zip(effective_limits, profile_limits)
    ):
        raise ManifestContractError(
            "effective isolation limits are looser than the pinned profile"
        )


@dataclass(frozen=True)
class TrainingManifestEntry:
    record: NormalizedExample
    reference_render_sha256s: tuple[str, ...]
    three_d_evidence: ThreeDRowEvidence | None

    @classmethod
    def from_dict(cls, value: object) -> TrainingManifestEntry:
        raw = _mapping(value, "training manifest entry")
        if set(raw) != _MANIFEST_ENTRY_FIELDS:
            raise ManifestContractError(
                "training manifest fields are incomplete or unknown"
            )
        record_data = _mapping(raw["record"], "training manifest record")
        if set(record_data) - _NORMALIZED_FIELDS:
            raise ManifestContractError("normalized record contains unknown fields")
        record = NormalizedExample.from_dict(record_data)
        reference_hashes = raw["reference_render_sha256s"]
        if not isinstance(reference_hashes, list):
            raise ManifestContractError("reference_render_sha256s must be a list")
        parsed_hashes = tuple(
            _require_sha256(item, "reference render SHA-256")
            for item in reference_hashes
        )
        evidence_value = raw["three_d_evidence"]
        evidence = (
            None
            if evidence_value is None
            else ThreeDRowEvidence.from_dict(evidence_value)
        )
        return cls(record, parsed_hashes, evidence)

    def to_dict(self) -> dict[str, object]:
        return {
            "record": self.record.to_dict(),
            "reference_render_sha256s": list(self.reference_render_sha256s),
            "three_d_evidence": (
                None
                if self.three_d_evidence is None
                else self.three_d_evidence.to_dict()
            ),
        }


def _json_line_without_duplicate_keys(line: str, line_number: int) -> object:
    def unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ManifestContractError(
                    f"duplicate JSON field {key!r} at line {line_number}"
                )
            result[key] = value
        return result

    try:
        return json.loads(line, object_pairs_hook=unique_pairs)
    except json.JSONDecodeError as error:
        raise ManifestContractError(
            f"invalid JSON at manifest line {line_number}"
        ) from error


def iter_training_manifest(
    path: Path,
    *,
    expected_split: Split,
    approved_profile: ApprovedIsolationProfile | None,
    expected_profile_sha256: str | None,
) -> Iterator[TrainingManifestEntry]:
    """Read one JSONL manifest lazily and validate per-row identity/evidence."""
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            entry = TrainingManifestEntry.from_dict(
                _json_line_without_duplicate_keys(line, line_number)
            )
            record = entry.record
            if record.split is not expected_split:
                raise ManifestContractError(
                    f"manifest {path} is {expected_split.value}, but row "
                    f"{record.sample_id} declares {record.split.value}"
                )
            validate_three_d_row_evidence(
                record,
                entry.reference_render_sha256s,
                entry.three_d_evidence,
                approved_profile=approved_profile,
                expected_profile_sha256=expected_profile_sha256,
            )
            yield entry


def manifest_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_training_manifests(
    manifest_paths: Mapping[Split, Path],
    *,
    dataset_root: Path,
    approved_profile: ApprovedIsolationProfile | None,
    expected_profile_sha256: str | None,
    official_target_hashes: Iterable[str] | None = None,
    experiments_config_path: Path | None = None,
) -> AuditReport:
    """Audit split files incrementally using the repository's strict row auditor."""
    if not manifest_paths:
        raise ManifestContractError("at least one split manifest is required")
    if any(
        split not in (Split.TRAIN, Split.VALIDATION, Split.TEST)
        for split in manifest_paths
    ):
        raise ManifestContractError(
            "manifest paths may only contain train/validation/test"
        )

    def records() -> Iterator[NormalizedExample]:
        for split in (Split.TRAIN, Split.VALIDATION, Split.TEST):
            path = manifest_paths.get(split)
            if path is None:
                continue
            for entry in iter_training_manifest(
                path,
                expected_split=split,
                approved_profile=approved_profile,
                expected_profile_sha256=expected_profile_sha256,
            ):
                yield entry.record

    strict_inventory = experiments_config_path is not None
    resolved_official_target_hashes = (
        tuple(official_target_hashes) if official_target_hashes is not None else None
    )
    report = audit_examples(
        records(),
        dataset_root=dataset_root,
        official_target_hashes=resolved_official_target_hashes,
        require_official_target_inventory=strict_inventory,
        require_source_authorization=strict_inventory,
        experiments_config_path=experiments_config_path,
    )
    if not report.passed:
        errors = [issue for issue in report.issues if issue.severity == "error"]
        raise ManifestContractError(
            "training manifest audit failed: "
            + "; ".join(f"{issue.code}: {issue.message}" for issue in errors[:8])
        )
    return report


@dataclass(frozen=True)
class ProcessorTokenInventoryEntry:
    sample_id: str
    split: Split
    task: Task
    processor_revision: str
    preprocessing_fingerprint: str
    token_counts: TokenCounts

    @classmethod
    def from_dict(cls, value: object) -> ProcessorTokenInventoryEntry:
        raw = _mapping(value, "processor inventory entry")
        allowed = {
            "schema_version",
            "sample_id",
            "split",
            "task",
            "processor_revision",
            "preprocessing_fingerprint",
            "token_counts",
        }
        if set(raw) != allowed or raw.get("schema_version") != 1:
            raise ManifestContractError("processor inventory schema/fields are invalid")
        try:
            split = Split(_require_nonempty_string(raw["split"], "inventory split"))
            task = Task(_require_nonempty_string(raw["task"], "inventory task"))
            counts = TokenCounts.from_dict(raw["token_counts"])
        except (TypeError, ValueError) as error:
            raise ManifestContractError(
                f"invalid processor inventory value: {error}"
            ) from error
        if split not in (Split.TRAIN, Split.VALIDATION):
            raise ManifestContractError(
                "token inventory may include train/validation only"
            )
        return cls(
            sample_id=_require_nonempty_string(raw["sample_id"], "inventory sample_id"),
            split=split,
            task=task,
            processor_revision=_require_nonempty_string(
                raw["processor_revision"], "processor revision"
            ),
            preprocessing_fingerprint=_require_sha256(
                raw["preprocessing_fingerprint"], "preprocessing fingerprint"
            ),
            token_counts=counts,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "sample_id": self.sample_id,
            "split": self.split.value,
            "task": self.task.value,
            "processor_revision": self.processor_revision,
            "preprocessing_fingerprint": self.preprocessing_fingerprint,
            "token_counts": self.token_counts.to_dict(),
        }


def validate_processor_inventory(
    manifest_entries: Iterable[TrainingManifestEntry],
    inventory_entries: Iterable[ProcessorTokenInventoryEntry],
    *,
    processor_revision: str,
    preprocessing_fingerprint: str,
) -> int:
    """Require exact train/validation coverage under one processor fingerprint."""
    _require_nonempty_string(processor_revision, "pinned processor revision")
    _require_sha256(preprocessing_fingerprint, "pinned preprocessing fingerprint")
    expected: dict[str, tuple[Split, Task]] = {}
    for entry in manifest_entries:
        record = entry.record
        if record.split not in (Split.TRAIN, Split.VALIDATION):
            continue
        if record.sample_id in expected:
            raise ManifestContractError(
                f"duplicate manifest sample_id: {record.sample_id}"
            )
        expected[record.sample_id] = (record.split, record.task)

    seen: set[str] = set()
    for entry in inventory_entries:
        if entry.sample_id in seen:
            raise ManifestContractError(
                f"duplicate processor inventory sample_id: {entry.sample_id}"
            )
        seen.add(entry.sample_id)
        expected_identity = expected.get(entry.sample_id)
        if expected_identity is None:
            raise ManifestContractError(
                f"processor inventory has an unmanifested row: {entry.sample_id}"
            )
        if (entry.split, entry.task) != expected_identity:
            raise ManifestContractError(
                f"processor inventory split/task mismatch: {entry.sample_id}"
            )
        if entry.processor_revision != processor_revision:
            raise ManifestContractError(
                f"processor revision mismatch: {entry.sample_id}"
            )
        if entry.preprocessing_fingerprint != preprocessing_fingerprint:
            raise ManifestContractError(
                f"preprocessing fingerprint mismatch: {entry.sample_id}"
            )
        if entry.token_counts.total <= 0 or entry.token_counts.supervised_output <= 0:
            raise ManifestContractError(
                f"processor returned empty supervised tokens: {entry.sample_id}"
            )

    missing = expected.keys() - seen
    if missing:
        raise ManifestContractError(
            f"processor inventory is missing {len(missing)} manifest rows"
        )
    return len(seen)


def load_processor_inventory(path: Path) -> Iterator[ProcessorTokenInventoryEntry]:
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            yield ProcessorTokenInventoryEntry.from_dict(
                _json_line_without_duplicate_keys(line, line_number)
            )
