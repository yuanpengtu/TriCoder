"""Streaming integrity checks for normalized manifests before training."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Collection, Iterable, Literal, Mapping

from tricoder.data.schema import (
    MessageRole,
    NormalizedExample,
    sample_identifier,
    Split,
    Task,
)
from tricoder.data.source_policy import load_pinned_source_policy_registry, SourceUse


Severity = Literal["error", "warning"]
ISSUE_LIMIT = 1000
SAFE_CASE_ID = re.compile(r"[A-Za-z0-9_.-]+")
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
IMAGE_SHA256_PREFIX = "image_sha256:"
IMAGE_REQUIRED_TASKS = {
    Task.IMAGE_TO_3D,
    Task.TWO_D_DIRECT,
    Task.TWO_D_REFINEMENT,
    Task.TWO_D_MULTI_TURN,
}


def target_hash_inventory_sha256(target_hashes: Iterable[str]) -> str | None:
    """Fingerprint unique lowercase SHA-256 target hashes deterministically.

    The digest is over sorted hashes, each followed by one newline. It fingerprints
    the hash set only; callers must record the inventory source and revision too.
    """
    hashes = frozenset(target_hashes)
    if any(
        not isinstance(digest, str)
        or len(digest) != 64
        or any(char not in "0123456789abcdef" for char in digest)
        for digest in hashes
    ):
        raise ValueError("target hashes must be lowercase SHA-256 hex digests")
    if not hashes:
        return None
    return hashlib.sha256(
        "".join(f"{digest}\n" for digest in sorted(hashes)).encode("ascii")
    ).hexdigest()


def canonical_json_sha256(value: object) -> str:
    """Hash canonical UTF-8 JSON using sorted keys and compact separators."""
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        while True:
            chunk = source_file.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class OfficialTargetInventory:
    """Validated, source-pinned official-target inventory loaded from JSON."""

    source_repository: str
    source_revision: str
    source_path: str
    source_uri: str
    inventory_sha256: str
    expected_case_count: int
    case_ids: frozenset[str]
    target_hashes: frozenset[str]
    target_hashes_by_case_id: Mapping[str, str]


def load_official_target_inventory(
    path: Path, expected_inventory_sha256: str | None = None
) -> OfficialTargetInventory:
    """Load and verify inventory provenance, coverage, and all content digests."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read official-target inventory: {path}") from error
    if not isinstance(document, Mapping):
        raise ValueError("official-target inventory must be a JSON object")
    schema_version = document.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != 1
    ):
        raise ValueError("unsupported official-target inventory schema_version")
    if document.get("inventory_type") != "official_code_target_hashes":
        raise ValueError("inventory_type must be official_code_target_hashes")
    if document.get("hash_algorithm") != "sha256":
        raise ValueError("hash_algorithm must be sha256")

    source = document.get("source")
    if not isinstance(source, Mapping):
        raise ValueError("official-target inventory source must be an object")
    source_repository = source.get("repository")
    source_revision = source.get("revision")
    source_path = source.get("path")
    source_uri = source.get("uri")
    if any(
        not isinstance(value, str) or not value.strip()
        for value in (source_repository, source_revision, source_path, source_uri)
    ):
        raise ValueError("inventory source repository/revision/path/uri are required")
    assert isinstance(source_repository, str)
    assert isinstance(source_revision, str)
    assert isinstance(source_path, str)
    assert isinstance(source_uri, str)
    if len(source_revision) != 40 or any(
        char not in "0123456789abcdef" for char in source_revision
    ):
        raise ValueError("source revision must be a lowercase 40-character commit SHA")

    expected_count = document.get("expected_case_count")
    actual_count = document.get("actual_case_count")
    targets = document.get("targets")
    if (
        isinstance(expected_count, bool)
        or not isinstance(expected_count, int)
        or expected_count <= 0
        or isinstance(actual_count, bool)
        or not isinstance(actual_count, int)
        or not isinstance(targets, list)
        or expected_count != actual_count
        or actual_count != len(targets)
    ):
        raise ValueError("inventory case counts do not match its target records")
    assert isinstance(expected_count, int)

    case_ids: set[str] = set()
    relative_paths: set[str] = set()
    target_hashes: set[str] = set()
    target_hashes_by_case_id: dict[str, str] = {}
    for target in targets:
        if not isinstance(target, Mapping):
            raise ValueError("each inventory target must be an object")
        case_id = target.get("case_id")
        relative_path = target.get("path")
        target_hash = target.get("sha256")
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (case_id, relative_path, target_hash)
        ):
            raise ValueError("each target requires case_id, path, and sha256")
        assert isinstance(case_id, str)
        assert isinstance(relative_path, str)
        assert isinstance(target_hash, str)
        if not SAFE_CASE_ID.fullmatch(case_id) or case_id in {".", ".."}:
            raise ValueError(f"inventory case ID is not safe: {case_id}")
        posix_path = PurePosixPath(relative_path)
        if (
            posix_path.is_absolute()
            or ".." in posix_path.parts
            or "\\" in relative_path
        ):
            raise ValueError(
                f"inventory target path is not relative and safe: {relative_path}"
            )
        if case_id in case_ids or relative_path in relative_paths:
            raise ValueError("inventory contains duplicate case IDs or target paths")
        case_ids.add(case_id)
        relative_paths.add(relative_path)
        target_hashes.add(target_hash)
        target_hashes_by_case_id[case_id] = target_hash

    hash_set_digest = target_hash_inventory_sha256(target_hashes)
    if (
        hash_set_digest is None
        or document.get("target_hash_set_sha256") != hash_set_digest
    ):
        raise ValueError("target_hash_set_sha256 does not match target records")
    unique_hash_count = document.get("unique_target_hash_count")
    if (
        isinstance(unique_hash_count, bool)
        or not isinstance(unique_hash_count, int)
        or unique_hash_count != len(target_hashes)
    ):
        raise ValueError("unique_target_hash_count does not match target records")

    inventory_sha256 = document.get("inventory_sha256")
    if not isinstance(inventory_sha256, str):
        raise ValueError("inventory_sha256 is required")
    payload = dict(document)
    payload.pop("inventory_sha256", None)
    if canonical_json_sha256(payload) != inventory_sha256:
        raise ValueError("inventory_sha256 does not match inventory contents")
    if expected_inventory_sha256 is not None:
        if (
            not isinstance(expected_inventory_sha256, str)
            or len(expected_inventory_sha256) != 64
            or any(char not in "0123456789abcdef" for char in expected_inventory_sha256)
        ):
            raise ValueError("expected inventory SHA-256 must be lowercase hexadecimal")
        if inventory_sha256 != expected_inventory_sha256:
            raise ValueError(
                "official-target inventory differs from the trusted digest"
            )

    return OfficialTargetInventory(
        source_repository=source_repository,
        source_revision=source_revision,
        source_path=source_path,
        source_uri=source_uri,
        inventory_sha256=inventory_sha256,
        expected_case_count=expected_count,
        case_ids=frozenset(case_ids),
        target_hashes=frozenset(target_hashes),
        target_hashes_by_case_id=MappingProxyType(target_hashes_by_case_id),
    )


def load_pinned_official_target_inventory(
    experiments_config_path: Path,
) -> tuple[Path, OfficialTargetInventory]:
    """Load the 3DCodeBench inventory and digest from the experiment config."""
    try:
        resolved_config = experiments_config_path.resolve(strict=True)
        config = json.loads(resolved_config.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(
            f"cannot read experiment config: {experiments_config_path}"
        ) from error
    if not isinstance(config, Mapping):
        raise ValueError("experiment config must be a JSON object")
    evaluation = config.get("evaluation")
    inventories = (
        evaluation.get("official_inventories")
        if isinstance(evaluation, Mapping)
        else None
    )
    inventory_config = (
        inventories.get("3dcodebench") if isinstance(inventories, Mapping) else None
    )
    if not isinstance(inventory_config, Mapping):
        raise ValueError("experiment config is missing the 3dcodebench inventory pin")

    artifact = inventory_config.get("artifact")
    expected_digest = inventory_config.get("expected_inventory_sha256")
    expected_repository = inventory_config.get("source_repository")
    expected_revision = inventory_config.get("source_revision")
    expected_source_path = inventory_config.get("source_path")
    expected_case_count = inventory_config.get("expected_case_count")
    if not isinstance(artifact, str) or not artifact.strip():
        raise ValueError("3dcodebench inventory artifact must be a non-empty path")
    artifact_posix = PurePosixPath(artifact)
    if (
        artifact != artifact.strip()
        or artifact_posix.is_absolute()
        or ".." in artifact_posix.parts
        or "\\" in artifact
        or "\x00" in artifact
    ):
        raise ValueError(
            "3dcodebench inventory artifact path must be safe and relative"
        )
    if not isinstance(expected_digest, str):
        raise ValueError("3dcodebench inventory expected digest must be a string")
    if any(
        not isinstance(value, str) or not value.strip()
        for value in (expected_repository, expected_revision, expected_source_path)
    ):
        raise ValueError("3dcodebench inventory source pins are incomplete")
    if (
        isinstance(expected_case_count, bool)
        or not isinstance(expected_case_count, int)
        or expected_case_count <= 0
    ):
        raise ValueError("3dcodebench expected_case_count must be a positive integer")

    project_root = resolved_config.parent.parent
    try:
        inventory_path = (project_root / Path(*artifact_posix.parts)).resolve(
            strict=True
        )
    except OSError as error:
        raise ValueError(
            f"cannot resolve 3dcodebench inventory artifact: {artifact}"
        ) from error
    if not inventory_path.is_relative_to(project_root):
        raise ValueError("3dcodebench inventory artifact escapes the project root")
    inventory = load_official_target_inventory(
        inventory_path, expected_inventory_sha256=expected_digest
    )
    if (
        inventory.source_repository != expected_repository
        or inventory.source_revision != expected_revision
        or inventory.source_path != expected_source_path
        or inventory.expected_case_count != expected_case_count
    ):
        raise ValueError(
            "3dcodebench inventory source/count differs from experiment config"
        )
    return inventory_path, inventory


@dataclass(frozen=True)
class AuditIssue:
    severity: Severity
    code: str
    message: str
    sample_id: str | None = None

    def to_dict(self) -> dict[str, str | None]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "sample_id": self.sample_id,
        }


@dataclass(frozen=True)
class AuditReport:
    total_rows: int
    rows_by_split: dict[str, int]
    rows_by_task: dict[str, int]
    groups_by_split: dict[str, int]
    token_totals: dict[str, int]
    tokenized_rows: int
    token_coverage_complete: bool
    official_target_inventory_checked: bool
    official_target_hash_count: int
    official_target_inventory_sha256: str | None
    official_target_inventory_manifest_sha256: str | None
    official_target_source_revision: str | None
    source_use_policy_checked: bool
    source_use_policy_sha256: str | None
    image_paths_checked: int
    issues: tuple[AuditIssue, ...]
    issues_truncated: bool

    @property
    def passed(self) -> bool:
        return not any(issue.severity == "error" for issue in self.issues)

    def to_dict(self) -> dict[str, object]:
        return {
            "total_rows": self.total_rows,
            "rows_by_split": dict(sorted(self.rows_by_split.items())),
            "rows_by_task": dict(sorted(self.rows_by_task.items())),
            "groups_by_split": dict(sorted(self.groups_by_split.items())),
            "token_totals": dict(sorted(self.token_totals.items())),
            "tokenized_rows": self.tokenized_rows,
            "token_coverage_complete": self.token_coverage_complete,
            "official_target_inventory_checked": self.official_target_inventory_checked,
            "official_target_hash_count": self.official_target_hash_count,
            "official_target_inventory_sha256": self.official_target_inventory_sha256,
            "official_target_inventory_manifest_sha256": self.official_target_inventory_manifest_sha256,
            "official_target_source_revision": self.official_target_source_revision,
            "source_use_policy_checked": self.source_use_policy_checked,
            "source_use_policy_sha256": self.source_use_policy_sha256,
            "image_paths_checked": self.image_paths_checked,
            "passed": self.passed,
            "issues_truncated": self.issues_truncated,
            "issues": [issue.to_dict() for issue in self.issues],
        }


def audit_examples(
    examples: Iterable[NormalizedExample],
    dataset_root: Path | None = None,
    require_token_counts: bool = False,
    official_target_hashes: Collection[str] | None = None,
    require_official_target_inventory: bool = False,
    official_target_inventory_path: Path | None = None,
    expected_official_target_inventory_sha256: str | None = None,
    require_source_authorization: bool = False,
    experiments_config_path: Path | None = None,
) -> AuditReport:
    """Audit provenance, target integrity, split isolation, images, and token coverage.

    The input is consumed as an iterator; source manifests need not be loaded in full.
    Missing processor-derived token counts are warnings unless explicitly required.
    ``official_target_inventory_path`` is loaded and verified as a provenance-pinned
    inventory JSON; a match in train or validation is a hard leakage error. Strict
    manifest audits load the inventory path and expected digest from
    ``experiments_config_path``; the artifact's self-digest alone is not a trust
    anchor. The same config supplies the source-use registry pin. Training rows
    require training approval; validation/test rows require evaluation approval.
    Strict inventory audits require this config, so callers cannot bypass either
    provenance or source-use authorization with an arbitrary digest string.
    The raw hash collection is retained for exploratory audits.
    """
    if (
        official_target_hashes is not None
        and official_target_inventory_path is not None
    ):
        raise ValueError("provide an inventory artifact or raw hashes, not both")
    if (
        expected_official_target_inventory_sha256 is not None
        and official_target_inventory_path is None
        and not (
            require_official_target_inventory and experiments_config_path is not None
        )
    ):
        raise ValueError("an expected inventory digest requires an inventory artifact")
    if experiments_config_path is not None and (
        require_official_target_inventory or official_target_inventory_path is not None
    ):
        pinned_path, validated_inventory = load_pinned_official_target_inventory(
            experiments_config_path
        )
        if official_target_inventory_path is not None:
            try:
                supplied_path = official_target_inventory_path.resolve(strict=True)
            except OSError as error:
                raise ValueError(
                    f"cannot resolve supplied official-target inventory: "
                    f"{official_target_inventory_path}"
                ) from error
            if supplied_path != pinned_path:
                raise ValueError(
                    "official-target inventory path differs from experiment config"
                )
        if (
            expected_official_target_inventory_sha256 is not None
            and expected_official_target_inventory_sha256
            != validated_inventory.inventory_sha256
        ):
            raise ValueError(
                "supplied official-target digest differs from experiment config"
            )
        official_target_inventory_path = pinned_path
    else:
        validated_inventory = (
            load_official_target_inventory(
                official_target_inventory_path,
                expected_inventory_sha256=expected_official_target_inventory_sha256,
            )
            if official_target_inventory_path is not None
            else None
        )
    validated_source_policy = (
        load_pinned_source_policy_registry(experiments_config_path)
        if experiments_config_path is not None
        else None
    )
    official_hashes = (
        validated_inventory.target_hashes
        if validated_inventory is not None
        else frozenset(official_target_hashes or ())
    )
    official_target_inventory_sha256 = target_hash_inventory_sha256(official_hashes)

    issues: list[AuditIssue] = []
    issues_truncated = False

    def add_issue(
        severity: Severity, code: str, message: str, sample_id: str | None = None
    ) -> None:
        nonlocal issues_truncated
        # Every error is kept so that `passed` sees it; only warnings are capped.
        if severity == "error" or len(issues) < ISSUE_LIMIT:
            issues.append(AuditIssue(severity, code, message, sample_id))
        else:
            issues_truncated = True

    official_target_inventory_checked = validated_inventory is not None
    if require_official_target_inventory and validated_inventory is None:
        add_issue(
            "error",
            "missing_official_target_inventory",
            "a validated provenance-pinned official-target inventory artifact is required",
        )
    if require_official_target_inventory and experiments_config_path is None:
        add_issue(
            "error",
            "missing_trusted_official_target_inventory_digest",
            "strict manifest audits must load the full inventory digest from trusted experiment config",
        )
    source_authorization_required = (
        require_source_authorization or require_official_target_inventory
    )
    if source_authorization_required and validated_source_policy is None:
        add_issue(
            "error",
            "missing_source_use_policy_registry",
            "a digest-pinned source-use policy from the experiment config is required",
        )

    total_rows = 0
    tokenized_rows = 0
    image_paths_checked = 0
    rows_by_split: Counter[str] = Counter()
    rows_by_task: Counter[str] = Counter()
    groups_by_split: dict[str, set[str]] = defaultdict(set)
    token_totals: Counter[str] = Counter()
    sample_ids: set[str] = set()
    group_splits: dict[str, set[str]] = defaultdict(set)
    target_splits: dict[str, set[str]] = defaultdict(set)
    image_hash_splits: dict[str, set[str]] = defaultdict(set)

    resolved_root = dataset_root.resolve() if dataset_root is not None else None

    for example in examples:
        total_rows += 1
        split = example.split.value
        task = example.task.value
        rows_by_split[split] += 1
        rows_by_task[task] += 1

        if example.sample_id in sample_ids:
            add_issue(
                "error",
                "duplicate_sample_id",
                "sample_id is not unique",
                example.sample_id,
            )
        sample_ids.add(example.sample_id)

        expected_id = sample_identifier(
            example.source,
            example.source_revision,
            example.source_record_id,
            example.task,
            example.target_variant,
        )
        if example.sample_id != expected_id:
            add_issue(
                "error",
                "unstable_sample_id",
                "sample_id does not match source identity",
                example.sample_id,
            )
        for name, value in (
            ("source", example.source),
            ("source_revision", example.source_revision),
            ("source_record_id", example.source_record_id),
            ("preprocessing_version", example.preprocessing_version),
            ("target_language", example.target_language),
        ):
            if not value.strip():
                add_issue(
                    "error", "missing_provenance", f"{name} is empty", example.sample_id
                )

        if validated_source_policy is not None and split != Split.EXCLUDED.value:
            source_use = (
                SourceUse.TRAINING
                if split == Split.TRAIN.value
                else SourceUse.EVALUATION
            )
            try:
                validated_source_policy.require_authorized(
                    example.source, example.source_revision, source_use
                )
            except (PermissionError, ValueError) as error:
                add_issue(
                    "error",
                    "source_use_not_authorized",
                    str(error),
                    example.sample_id,
                )

        if not example.target_code.strip():
            add_issue(
                "error", "empty_target", "target_code is empty", example.sample_id
            )
        actual_target_hash = hashlib.sha256(
            example.target_code.encode("utf-8")
        ).hexdigest()
        if example.content_hashes.get("target_sha256") != actual_target_hash:
            add_issue(
                "error",
                "target_hash_mismatch",
                "target hash does not match target_code",
                example.sample_id,
            )
        if (
            split in (Split.TRAIN.value, Split.VALIDATION.value)
            and actual_target_hash in official_hashes
        ):
            add_issue(
                "error",
                "official_target_overlap",
                "train/validation target matches the authoritative official-target inventory",
                example.sample_id,
            )
        if split != Split.EXCLUDED.value:
            prior_splits = target_splits[actual_target_hash]
            if prior_splits and split not in prior_splits:
                add_issue(
                    "error",
                    "cross_split_target_duplicate",
                    "identical target code occurs in multiple active splits",
                    example.sample_id,
                )
            prior_splits.add(split)

        if not example.messages:
            add_issue(
                "error",
                "empty_messages",
                "messages must contain at least one turn",
                example.sample_id,
            )
        else:
            for message in example.messages:
                if message.role not in (
                    MessageRole.SYSTEM,
                    MessageRole.USER,
                    MessageRole.ASSISTANT,
                ):
                    add_issue(
                        "error",
                        "invalid_message_role",
                        "message role is not supported",
                        example.sample_id,
                    )
            final_message = example.messages[-1]
            if final_message.role is not MessageRole.ASSISTANT:
                add_issue(
                    "error",
                    "missing_final_assistant",
                    "last message must be the supervised assistant target",
                    example.sample_id,
                )
            elif final_message.text != example.target_code:
                add_issue(
                    "error",
                    "target_message_mismatch",
                    "final assistant text must match target_code exactly",
                    example.sample_id,
                )

        if example.task in IMAGE_REQUIRED_TASKS and not example.image_paths:
            add_issue(
                "error",
                "missing_task_image",
                f"{task} requires at least one image",
                example.sample_id,
            )

        for image_path in example.image_paths:
            path = Path(image_path)
            if path.is_absolute():
                add_issue(
                    "error",
                    "absolute_image_path",
                    "image paths must be manifest-relative",
                    example.sample_id,
                )
                continue
            if "\x00" in image_path or "\\" in image_path or ".." in path.parts:
                add_issue(
                    "error",
                    "invalid_image_path",
                    "image paths must be safe root-relative paths",
                    example.sample_id,
                )
                continue
            if resolved_root is not None:
                try:
                    candidate = (resolved_root / path).resolve()
                except (OSError, RuntimeError, ValueError):
                    add_issue(
                        "error",
                        "invalid_image_path",
                        f"image path cannot be resolved: {image_path}",
                        example.sample_id,
                    )
                    continue
                if not candidate.is_relative_to(resolved_root):
                    add_issue(
                        "error",
                        "image_path_escape",
                        "image path escapes dataset_root",
                        example.sample_id,
                    )
                    continue
                image_paths_checked += 1
                if not candidate.is_file():
                    add_issue(
                        "error",
                        "missing_image",
                        f"image does not exist: {image_path}",
                        example.sample_id,
                    )

        if split != Split.EXCLUDED.value and not example.group_id:
            add_issue(
                "error",
                "missing_lineage_group",
                "included examples require a factory/template lineage group",
                example.sample_id,
            )
        if example.group_id:
            # Quarantined rows are reported, but do not create active split
            # membership or a false lineage-overlap failure.
            if split != Split.EXCLUDED.value:
                group_splits[example.group_id].add(split)
            groups_by_split[split].add(example.group_id)
        if example.official_test and split != Split.TEST.value:
            add_issue(
                "error",
                "official_test_reassigned",
                "official test examples must remain in the test split",
                example.sample_id,
            )
        if split == Split.EXCLUDED.value and not example.exclusion_reason:
            add_issue(
                "error",
                "missing_exclusion_reason",
                "excluded examples require an exclusion reason",
                example.sample_id,
            )

        for content_name, digest in example.content_hashes.items():
            if not isinstance(content_name, str) or not isinstance(digest, str):
                add_issue(
                    "error",
                    "invalid_content_hash",
                    "content hash names and values must be strings",
                    example.sample_id,
                )
                continue
            if not content_name.startswith(IMAGE_SHA256_PREFIX):
                continue

            image_path_value = content_name[len(IMAGE_SHA256_PREFIX) :]
            relative_image_path = Path(image_path_value)
            if (
                not image_path_value
                or "\x00" in image_path_value
                or "\\" in image_path_value
                or relative_image_path.is_absolute()
                or ".." in relative_image_path.parts
            ):
                add_issue(
                    "error",
                    "invalid_image_hash_path",
                    "image hash keys must contain safe root-relative paths",
                    example.sample_id,
                )
            elif not SHA256_HEX.fullmatch(digest):
                add_issue(
                    "error",
                    "invalid_image_hash",
                    "image content hashes must be lowercase SHA-256 digests",
                    example.sample_id,
                )
            elif resolved_root is not None:
                try:
                    hashed_image_path = (resolved_root / relative_image_path).resolve(
                        strict=True
                    )
                    if (
                        not hashed_image_path.is_relative_to(resolved_root)
                        or not hashed_image_path.is_file()
                    ):
                        raise ValueError(
                            "image hash path is missing or escapes its root"
                        )
                    actual_image_hash = _sha256_file(hashed_image_path)
                except (OSError, RuntimeError, ValueError):
                    add_issue(
                        "error",
                        "invalid_image_hash_path",
                        f"image hash path is missing, unreadable, or escapes dataset_root: {image_path_value}",
                        example.sample_id,
                    )
                else:
                    if actual_image_hash != digest:
                        add_issue(
                            "error",
                            "image_hash_mismatch",
                            f"image hash does not match file contents: {image_path_value}",
                            example.sample_id,
                        )
            if split != Split.EXCLUDED.value and SHA256_HEX.fullmatch(digest):
                image_hash_splits[digest].add(split)

        if example.token_counts is None:
            add_issue(
                "error" if require_token_counts else "warning",
                "missing_token_counts",
                "processor-derived token counts are not available",
                example.sample_id,
            )
        else:
            tokenized_rows += 1
            token_totals["input_text"] += example.token_counts.input_text
            token_totals["visual"] += example.token_counts.visual
            token_totals["output_text"] += example.token_counts.output_text
            token_totals["supervised_output"] += example.token_counts.supervised_output
            token_totals["total"] += example.token_counts.total
            if not example.processor_revision:
                add_issue(
                    "error",
                    "missing_processor_revision",
                    "token counts require a pinned processor_revision",
                    example.sample_id,
                )

    for group_id, splits in group_splits.items():
        if len(splits) > 1:
            add_issue(
                "error",
                "lineage_split_overlap",
                f"lineage group {group_id!r} occurs in multiple splits: {sorted(splits)}",
            )

    for digest, splits in image_hash_splits.items():
        if len(splits) > 1:
            add_issue(
                "warning",
                "cross_split_image_duplicate",
                f"image hash {digest} occurs in multiple splits: {sorted(splits)}",
            )

    if total_rows == 0:
        add_issue("error", "empty_manifest", "manifest contains no examples")

    token_coverage_complete = total_rows > 0 and tokenized_rows == total_rows
    return AuditReport(
        total_rows=total_rows,
        rows_by_split=dict(rows_by_split),
        rows_by_task=dict(rows_by_task),
        groups_by_split={
            split: len(groups) for split, groups in groups_by_split.items()
        },
        token_totals=dict(token_totals),
        tokenized_rows=tokenized_rows,
        token_coverage_complete=token_coverage_complete,
        official_target_inventory_checked=official_target_inventory_checked,
        official_target_hash_count=len(official_hashes),
        official_target_inventory_sha256=official_target_inventory_sha256,
        official_target_inventory_manifest_sha256=(
            validated_inventory.inventory_sha256
            if validated_inventory is not None
            else None
        ),
        official_target_source_revision=(
            validated_inventory.source_revision
            if validated_inventory is not None
            else None
        ),
        source_use_policy_checked=validated_source_policy is not None,
        source_use_policy_sha256=(
            validated_source_policy.registry_sha256
            if validated_source_policy is not None
            else None
        ),
        image_paths_checked=image_paths_checked,
        issues=tuple(issues),
        issues_truncated=issues_truncated,
    )
