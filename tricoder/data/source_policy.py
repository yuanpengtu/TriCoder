"""Fail-closed use authorization keyed by immutable source identity."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Mapping


class SourceUse(str, Enum):
    TRAINING = "training"
    EVALUATION = "evaluation"
    REDISTRIBUTION = "redistribution"


class AuthorizationStatus(str, Enum):
    APPROVED = "approved"
    PENDING = "pending"
    DENIED = "denied"


def source_policy_registry_sha256(document: Mapping[str, object]) -> str:
    """Hash the complete parsed registry using canonical UTF-8 JSON."""
    return hashlib.sha256(
        json.dumps(
            document,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class SourcePolicy:
    source_id: str
    revision: str
    license_metadata: str | None
    authorizations: Mapping[SourceUse, AuthorizationStatus]
    decision_note: str
    evidence: tuple[str, ...]


@dataclass(frozen=True)
class SourcePolicyRegistry:
    policies: Mapping[tuple[str, str], SourcePolicy]
    registry_sha256: str

    def require_authorized(
        self, source_id: str, revision: str, use: SourceUse
    ) -> SourcePolicy:
        """Return an exact-revision policy or fail closed for every other case."""
        if not isinstance(use, SourceUse):
            raise TypeError("use must be a supported SourceUse value")
        policy = self.policies.get((source_id, revision))
        if policy is None:
            raise ValueError(
                f"no source-use policy exists for {source_id!r}@{revision!r}"
            )
        status = policy.authorizations[use]
        if status is not AuthorizationStatus.APPROVED:
            raise PermissionError(
                f"{use.value} use is {status.value} for {source_id!r}@{revision!r}"
            )
        return policy


def load_source_policy_registry(
    path: Path, expected_registry_sha256: str
) -> SourcePolicyRegistry:
    """Load a registry only when its full digest matches a trusted config pin."""
    if (
        not isinstance(expected_registry_sha256, str)
        or len(expected_registry_sha256) != 64
        or any(char not in "0123456789abcdef" for char in expected_registry_sha256)
    ):
        raise ValueError("expected registry digest must be lowercase SHA-256")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read source-use policy registry: {path}") from error
    if not isinstance(document, Mapping):
        raise ValueError("source-use policy registry must use schema_version 1")
    schema_version = document.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != 1
    ):
        raise ValueError("source-use policy schema_version must be an integer")
    raw_policies = document.get("sources")
    if not isinstance(raw_policies, list) or not raw_policies:
        raise ValueError("source-use policy registry requires a non-empty sources list")

    actual_digest = source_policy_registry_sha256(document)
    if actual_digest != expected_registry_sha256:
        raise ValueError("source-use policy registry differs from the trusted digest")

    policies: dict[tuple[str, str], SourcePolicy] = {}
    required_use_names = {use.value for use in SourceUse}
    for raw_policy in raw_policies:
        if not isinstance(raw_policy, Mapping):
            raise ValueError("each source-use policy must be an object")
        source_id = raw_policy.get("source_id")
        revision = raw_policy.get("revision")
        license_metadata = raw_policy.get("license_metadata")
        decision_note = raw_policy.get("decision_note")
        evidence = raw_policy.get("evidence")
        authorizations = raw_policy.get("authorizations")
        if (
            not isinstance(source_id, str)
            or not source_id.strip()
            or source_id != source_id.strip()
            or "\x00" in source_id
            or not isinstance(revision, str)
            or not revision.strip()
            or revision != revision.strip()
            or "\x00" in revision
        ):
            raise ValueError(
                "source-use policy requires an exact source ID and revision"
            )
        if license_metadata is not None and (
            not isinstance(license_metadata, str) or not license_metadata.strip()
        ):
            raise ValueError("license_metadata must be a non-empty string or null")
        if not isinstance(decision_note, str) or not decision_note.strip():
            raise ValueError("source-use policy requires a decision_note")
        if not isinstance(evidence, list) or any(
            not isinstance(item, str) or not item.strip() for item in evidence
        ):
            raise ValueError(
                "source-use policy evidence must be a list of non-empty strings"
            )
        if (
            not isinstance(authorizations, Mapping)
            or set(authorizations) != required_use_names
        ):
            raise ValueError(
                "authorizations must specify training, evaluation, and redistribution"
            )

        parsed_authorizations: dict[SourceUse, AuthorizationStatus] = {}
        for use in SourceUse:
            status = authorizations[use.value]
            if not isinstance(status, str):
                raise ValueError(f"{use.value} authorization must be a string")
            try:
                parsed_authorizations[use] = AuthorizationStatus(status)
            except ValueError as error:
                raise ValueError(
                    f"unsupported {use.value} authorization status: {status}"
                ) from error

        key = (source_id, revision)
        if key in policies:
            raise ValueError(f"duplicate source-use policy key: {source_id}@{revision}")
        policies[key] = SourcePolicy(
            source_id=source_id,
            revision=revision,
            license_metadata=license_metadata,
            authorizations=MappingProxyType(parsed_authorizations),
            decision_note=decision_note,
            evidence=tuple(evidence),
        )

    return SourcePolicyRegistry(
        policies=MappingProxyType(policies),
        registry_sha256=actual_digest,
    )


def load_pinned_source_policy_registry(
    experiments_config_path: Path,
) -> SourcePolicyRegistry:
    """Load the registry only through its digest pin in ``experiments.json``."""
    try:
        resolved_config = experiments_config_path.resolve(strict=True)
        config = json.loads(resolved_config.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"cannot read experiment config: {experiments_config_path}"
        ) from error
    if not isinstance(config, Mapping):
        raise ValueError("experiment config must be a JSON object")
    policy_config = config.get("source_use_policy")
    if not isinstance(policy_config, Mapping):
        raise ValueError("experiment config is missing source_use_policy")
    artifact = policy_config.get("artifact")
    expected_digest = policy_config.get("expected_registry_sha256")
    if not isinstance(artifact, str) or not artifact.strip():
        raise ValueError("source_use_policy.artifact must be a non-empty path")
    artifact_posix = PurePosixPath(artifact)
    if (
        artifact_posix.is_absolute()
        or ".." in artifact_posix.parts
        or "\\" in artifact
        or "\x00" in artifact
    ):
        raise ValueError("source-use policy artifact path must be safe and relative")
    project_root = resolved_config.parent.parent
    try:
        resolved_artifact = (project_root / Path(*artifact_posix.parts)).resolve(
            strict=True
        )
    except OSError as error:
        raise ValueError(
            f"cannot resolve source-use policy artifact: {artifact}"
        ) from error
    if not resolved_artifact.is_relative_to(project_root):
        raise ValueError("source-use policy artifact escapes the project root")
    if not isinstance(expected_digest, str):
        raise ValueError("source_use_policy.expected_registry_sha256 must be a string")
    return load_source_policy_registry(resolved_artifact, expected_digest)
