#!/usr/bin/env python3

"""Audit local 3DCode Parquet rows, preview assets, and source targets without writes."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast, Iterable, Mapping

import pyarrow.parquet as parquet
from tricoder.data.three_dcode_source import normalize_3dcode_family


REQUIRED_COLUMNS = (
    "factory",
    "preview",
    "caption_object",
    "caption_create_3D_object",
    "code",
    "code_geo",
)
DEFAULT_README_ROW_COUNT = 12_720
MISSING_PATH_SAMPLE_LIMIT = 10
DUPLICATE_GROUP_SAMPLE_LIMIT = 20
SOURCE_FILE_PROBLEM_SAMPLE_LIMIT = 10
DEFAULT_AST_SAMPLE_FRACTION = 0.125
BENCHMARK_OVERLAP_SAMPLE_LIMIT = 20
BENCHMARK_MATCH_DETAIL_LIMIT = 300
FACTORY_INSTANCE_PATTERN = re.compile(r"^(?P<family>.+)_(?P<index>\d{3})$")
BENCHMARK_CATEGORY_PATTERN = re.compile(r"^(?P<family>.+)_seed\d+$")


@dataclass
class AuditState:
    field_missing: Counter[str] = field(default_factory=Counter)
    code_hash_counts: Counter[str] = field(default_factory=Counter)
    code_geo_hash_counts: Counter[str] = field(default_factory=Counter)
    code_geo_hash_factory_ids: dict[str, set[str]] = field(default_factory=dict)
    factory_row_counts: Counter[str] = field(default_factory=Counter)
    family_row_counts: Counter[str] = field(default_factory=Counter)
    factory_ids_by_family: dict[str, set[str]] = field(default_factory=dict)
    code_hash_factory_counts: dict[str, Counter[str]] = field(default_factory=dict)
    code_hash_family_counts: dict[str, Counter[str]] = field(default_factory=dict)
    code_hash_preview_paths: dict[str, set[str]] = field(default_factory=dict)
    code_hash_code_geo_hashes: dict[str, set[str]] = field(default_factory=dict)
    code_hash_caption_object_values: dict[str, set[str]] = field(default_factory=dict)
    code_hash_creation_caption_values: dict[str, set[str]] = field(default_factory=dict)
    source_target_counts: dict[str, Counter[str]] = field(
        default_factory=lambda: {"code": Counter(), "code_geo": Counter()}
    )
    source_target_problem_samples: dict[str, list[dict[str, str]]] = field(
        default_factory=lambda: {"code": [], "code_geo": []}
    )
    preview_path_counts: Counter[str] = field(default_factory=Counter)
    source_columns: set[str] = field(default_factory=set)
    row_count: int = 0
    preview_references: int = 0
    preview_files_found: int = 0
    invalid_preview_paths: int = 0
    missing_preview_samples: list[str] = field(default_factory=list)


def normalize_factory_family(factory_id: str) -> str:
    """Map source factory/instance directory names to their shared family ID."""
    return normalize_3dcode_family(factory_id)


def should_compare_ast(factory_id: str, sample_fraction: float) -> bool:
    """Select a stable family-root/first-instance AST sample."""
    if not 0.0 <= sample_fraction <= 1.0:
        raise ValueError("AST sample fraction must be between 0 and 1")
    if sample_fraction == 0.0:
        return False
    if sample_fraction == 1.0:
        return True

    instance_match = FACTORY_INSTANCE_PATTERN.fullmatch(factory_id)
    is_family_root = factory_id.endswith("Factory")
    is_first_instance = (
        instance_match is not None and instance_match.group("index") == "000"
    )
    if not is_family_root and not is_first_instance:
        return False

    family = normalize_factory_family(factory_id)
    sample_value = int(hashlib.sha256(family.encode("utf-8")).hexdigest()[:8], 16)
    return sample_value < int(sample_fraction * (1 << 32))


def audit_benchmark_family_name_overlap(
    train_family_ids: Iterable[str],
    benchmark_root: Path | None,
    train_code_hashes: Iterable[str] = (),
    train_code_geo_hashes: Iterable[str] = (),
    train_code_factory_ids_by_hash: Mapping[str, Iterable[str]] | None = None,
    train_code_geo_factory_ids_by_hash: Mapping[str, Iterable[str]] | None = None,
) -> dict[str, object]:
    """Compare family names and exact script hashes without claiming semantic leakage."""
    train_families = set(train_family_ids)
    train_code_hash_set = set(train_code_hashes)
    train_code_geo_hash_set = set(train_code_geo_hashes)
    if benchmark_root is None or not benchmark_root.is_dir():
        return {
            "checked": False,
            "benchmark_root": str(benchmark_root) if benchmark_root else None,
        }

    benchmark_families: set[str] = set()
    unmatched_directory_names: list[str] = []
    test_script_count = 0
    test_script_missing_count = 0
    test_script_unreadable_count = 0
    test_script_code_hash_matches = 0
    test_script_code_geo_hash_matches = 0
    test_script_any_target_hash_matches = 0
    test_script_hash_match_samples: list[str] = []
    test_script_hash_match_details: list[dict[str, object]] = []
    for path in sorted(benchmark_root.iterdir()):
        if not path.is_dir():
            continue
        match = BENCHMARK_CATEGORY_PATTERN.fullmatch(path.name)
        if match:
            benchmark_families.add(match.group("family"))
            target_script = path / f"{path.name}.py"
            if not target_script.is_file():
                test_script_missing_count += 1
                continue
            try:
                target_hash = hashlib.sha256(target_script.read_bytes()).hexdigest()
            except OSError:
                test_script_unreadable_count += 1
                continue
            test_script_count += 1
            matches_code = target_hash in train_code_hash_set
            matches_code_geo = target_hash in train_code_geo_hash_set
            test_script_code_hash_matches += int(matches_code)
            test_script_code_geo_hash_matches += int(matches_code_geo)
            if matches_code or matches_code_geo:
                test_script_any_target_hash_matches += 1
                if len(test_script_hash_match_samples) < BENCHMARK_OVERLAP_SAMPLE_LIMIT:
                    test_script_hash_match_samples.append(path.name)
                if len(test_script_hash_match_details) < BENCHMARK_MATCH_DETAIL_LIMIT:
                    test_script_hash_match_details.append(
                        {
                            "benchmark_category": path.name,
                            "train_code_factory_ids": sorted(
                                (train_code_factory_ids_by_hash or {}).get(
                                    target_hash, ()
                                )
                            ),
                            "train_code_geo_factory_ids": sorted(
                                (train_code_geo_factory_ids_by_hash or {}).get(
                                    target_hash, ()
                                )
                            ),
                        }
                    )
        else:
            unmatched_directory_names.append(path.name)

    overlap = train_families & benchmark_families
    return {
        "checked": True,
        "benchmark_root": str(benchmark_root),
        "normalization_rule": "strip a trailing _seed<N> from immediate benchmark directory names",
        "train_family_count": len(train_families),
        "benchmark_category_count": len(benchmark_families),
        "family_name_overlap_count": len(overlap),
        "benchmark_category_overlap_fraction": (
            len(overlap) / len(benchmark_families) if benchmark_families else 0.0
        ),
        "overlap_sample": sorted(overlap)[:BENCHMARK_OVERLAP_SAMPLE_LIMIT],
        "train_only_sample": sorted(train_families - benchmark_families)[
            :BENCHMARK_OVERLAP_SAMPLE_LIMIT
        ],
        "benchmark_only_sample": sorted(benchmark_families - train_families)[
            :BENCHMARK_OVERLAP_SAMPLE_LIMIT
        ],
        "unmatched_benchmark_directory_count": len(unmatched_directory_names),
        "unmatched_benchmark_directory_sample": unmatched_directory_names[
            :BENCHMARK_OVERLAP_SAMPLE_LIMIT
        ],
        "test_script_count": test_script_count,
        "test_script_missing_count": test_script_missing_count,
        "test_script_unreadable_count": test_script_unreadable_count,
        "test_script_exact_hash_matches_train_code": test_script_code_hash_matches,
        "test_script_exact_hash_matches_train_code_geo": test_script_code_geo_hash_matches,
        "test_script_exact_hash_matches_any_train_target": test_script_any_target_hash_matches,
        "test_script_hash_match_sample": test_script_hash_match_samples,
        "test_script_exact_hash_match_details": test_script_hash_match_details,
        "test_script_hash_comparison": "UTF-8 source text SHA-256 equality only; formatting/AST equivalence is not counted",
    }


def compare_source_file(
    asset_root: Path,
    factory_id: str,
    filename_suffix: str,
    expected_contents: str,
    compare_ast: bool,
) -> tuple[str, str, dict[str, object]]:
    """Compare a Parquet target with its corresponding file without executing it."""
    filename = f"{factory_id}{filename_suffix}"
    path = (asset_root / factory_id / filename).resolve()
    if not path.is_relative_to(asset_root):
        return "invalid_path", filename, {}
    relative_path = path.relative_to(asset_root).as_posix()
    if not path.is_file():
        return "missing_file", relative_path, {}
    try:
        actual_contents = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return "unreadable_file", relative_path, {}

    return compare_source_contents(
        relative_path, expected_contents, actual_contents, compare_ast
    )


def parse_source_ast(contents: str) -> str | None:
    """Return a stable AST representation, or None for invalid Python syntax."""
    try:
        return ast.dump(ast.parse(contents), include_attributes=False)
    except (SyntaxError, ValueError, RecursionError):
        return None


def source_mismatch_details(
    expected_contents: str, actual_contents: str
) -> dict[str, object]:
    """Describe the first textual difference between two source strings."""
    mismatch_offset = next(
        (
            index
            for index, (expected_char, actual_char) in enumerate(
                zip(expected_contents, actual_contents)
            )
            if expected_char != actual_char
        ),
        min(len(expected_contents), len(actual_contents)),
    )
    excerpt_start = max(0, mismatch_offset - 40)
    excerpt_end = mismatch_offset + 80
    return {
        "expected_characters": len(expected_contents),
        "source_characters": len(actual_contents),
        "first_mismatch_offset": mismatch_offset,
        "expected_excerpt": repr(expected_contents[excerpt_start:excerpt_end]),
        "source_excerpt": repr(actual_contents[excerpt_start:excerpt_end]),
    }


def compare_source_contents(
    relative_path: str,
    expected_contents: str,
    actual_contents: str,
    compare_ast: bool,
) -> tuple[str, str, dict[str, object]]:
    """Classify source equality and optional AST equivalence."""
    if actual_contents == expected_contents:
        if compare_ast and parse_source_ast(expected_contents) is None:
            return "target_syntax_error", relative_path, {}
        return "exact_match", relative_path, {}
    if not compare_ast:
        return (
            "text_mismatch",
            relative_path,
            {
                "expected_characters": len(expected_contents),
                "source_characters": len(actual_contents),
            },
        )
    expected_ast = parse_source_ast(expected_contents)
    if expected_ast is None:
        return "target_syntax_error", relative_path, {}
    actual_ast = parse_source_ast(actual_contents)
    if actual_ast is None:
        return "source_syntax_error", relative_path, {}
    if expected_ast == actual_ast:
        return "ast_equivalent", relative_path, {}
    return (
        "ast_mismatch",
        relative_path,
        source_mismatch_details(expected_contents, actual_contents),
    )


def _audit_source_targets(
    record: Mapping[str, object],
    factory: str,
    asset_root: Path,
    ast_sample_fraction: float,
    state: AuditState,
) -> None:
    compare_ast = should_compare_ast(factory, ast_sample_fraction)
    for target_name, suffix in (("code", ".py"), ("code_geo", "_geo.py")):
        target_value = record.get(target_name)
        if not isinstance(target_value, str) or not target_value.strip():
            continue
        counts = state.source_target_counts[target_name]
        counts["references"] += 1
        if compare_ast:
            counts["ast_sampled_references"] += 1
        status, relative_path, mismatch_details = compare_source_file(
            asset_root, factory, suffix, target_value, compare_ast
        )
        counts[status] += 1
        if status not in {
            "exact_match",
            "missing_file",
            "invalid_path",
            "unreadable_file",
        }:
            counts["nonidentical_text"] += 1
        if (
            status not in {"exact_match", "ast_equivalent", "text_mismatch"}
            and len(state.source_target_problem_samples[target_name])
            < SOURCE_FILE_PROBLEM_SAMPLE_LIMIT
        ):
            state.source_target_problem_samples[target_name].append(
                {
                    "factory": factory,
                    "path": relative_path,
                    "status": status,
                    **{key: str(value) for key, value in mismatch_details.items()},
                }
            )


def _audit_code_hashes(
    record: Mapping[str, object], factory: str, family: str, state: AuditState
) -> str | None:
    code_geo = record.get("code_geo")
    code_geo_digest = None
    if isinstance(code_geo, str) and code_geo.strip():
        code_geo_digest = hashlib.sha256(code_geo.encode("utf-8")).hexdigest()
        state.code_geo_hash_counts[code_geo_digest] += 1
        state.code_geo_hash_factory_ids.setdefault(code_geo_digest, set()).add(factory)

    code = record.get("code")
    if not isinstance(code, str) or not code.strip():
        return None
    code_digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
    state.code_hash_counts[code_digest] += 1
    state.code_hash_factory_counts.setdefault(code_digest, Counter())[factory] += 1
    state.code_hash_family_counts.setdefault(code_digest, Counter())[family] += 1
    if code_geo_digest is not None:
        state.code_hash_code_geo_hashes.setdefault(code_digest, set()).add(
            code_geo_digest
        )

    for column, target in (
        ("caption_object", state.code_hash_caption_object_values),
        ("caption_create_3D_object", state.code_hash_creation_caption_values),
    ):
        value = record.get(column)
        if isinstance(value, str) and value.strip():
            target.setdefault(code_digest, set()).add(value)
    return code_digest


def _audit_preview(
    record: Mapping[str, object],
    code_digest: str | None,
    asset_root: Path,
    state: AuditState,
) -> None:
    preview = record.get("preview")
    if not isinstance(preview, str) or not preview.strip():
        return
    state.preview_references += 1
    state.preview_path_counts[preview] += 1
    if code_digest is not None:
        state.code_hash_preview_paths.setdefault(code_digest, set()).add(preview)

    path = Path(preview)
    candidate = (asset_root / path).resolve()
    if path.is_absolute() or not candidate.is_relative_to(asset_root):
        state.invalid_preview_paths += 1
        if len(state.missing_preview_samples) < MISSING_PATH_SAMPLE_LIMIT:
            state.missing_preview_samples.append(preview)
        return
    if candidate.is_file():
        state.preview_files_found += 1
    elif len(state.missing_preview_samples) < MISSING_PATH_SAMPLE_LIMIT:
        state.missing_preview_samples.append(preview)


def _audit_record(
    record: Mapping[str, object],
    asset_root: Path,
    ast_sample_fraction: float,
    state: AuditState,
) -> None:
    state.row_count += 1
    state.source_columns.update(record)
    for column in REQUIRED_COLUMNS:
        value = record.get(column)
        if not isinstance(value, str) or not value.strip():
            state.field_missing[column] += 1

    factory_value = record.get("factory")
    factory = (
        factory_value.strip()
        if isinstance(factory_value, str) and factory_value.strip()
        else "<missing>"
    )
    state.factory_row_counts[factory] += 1
    family = normalize_factory_family(factory)
    state.family_row_counts[family] += 1
    state.factory_ids_by_family.setdefault(family, set()).add(factory)

    _audit_source_targets(record, factory, asset_root, ast_sample_fraction, state)
    code_digest = _audit_code_hashes(record, factory, family, state)
    _audit_preview(record, code_digest, asset_root, state)


def audit_records(
    records: Iterable[Mapping[str, object]],
    asset_root: Path,
    expected_row_count: int = DEFAULT_README_ROW_COUNT,
    ast_sample_fraction: float = 1.0,
    benchmark_root: Path | None = None,
) -> dict[str, object]:
    """Summarize fields, source-file comparisons, exact-code repeats, and previews."""
    if not 0.0 <= ast_sample_fraction <= 1.0:
        raise ValueError("AST sample fraction must be between 0 and 1")
    asset_root = asset_root.resolve()
    if benchmark_root is None:
        sibling_benchmark_root = asset_root.parent / "3DCodeBench"
        if sibling_benchmark_root.is_dir():
            benchmark_root = sibling_benchmark_root
    state = AuditState()
    for record in records:
        _audit_record(record, asset_root, ast_sample_fraction, state)

    field_missing = state.field_missing
    code_hash_counts = state.code_hash_counts
    code_geo_hash_counts = state.code_geo_hash_counts
    code_geo_hash_factory_ids = state.code_geo_hash_factory_ids
    factory_row_counts = state.factory_row_counts
    family_row_counts = state.family_row_counts
    factory_ids_by_family = state.factory_ids_by_family
    code_hash_factory_counts = state.code_hash_factory_counts
    code_hash_family_counts = state.code_hash_family_counts
    code_hash_preview_paths = state.code_hash_preview_paths
    code_hash_code_geo_hashes = state.code_hash_code_geo_hashes
    code_hash_caption_object_values = state.code_hash_caption_object_values
    code_hash_creation_caption_values = state.code_hash_creation_caption_values
    source_target_counts = state.source_target_counts
    source_target_problem_samples = state.source_target_problem_samples
    preview_path_counts = state.preview_path_counts
    source_columns = state.source_columns
    row_count = state.row_count
    preview_references = state.preview_references
    preview_files_found = state.preview_files_found
    invalid_preview_paths = state.invalid_preview_paths
    missing_preview_samples = state.missing_preview_samples

    missing_preview_references = preview_references - preview_files_found
    duplicate_code_rows = sum(count - 1 for count in code_hash_counts.values())
    duplicate_preview_rows = sum(count - 1 for count in preview_path_counts.values())
    duplicate_code_groups: list[dict[str, object]] = []
    duplicate_groups_by_family_count: Counter[int] = Counter()
    duplicate_excess_rows_within_factory_id = 0
    duplicate_excess_rows_across_instances_within_family = 0
    duplicate_excess_rows_across_families = 0
    for code_digest, factory_counts in code_hash_factory_counts.items():
        group_rows = sum(factory_counts.values())
        if group_rows <= 1:
            continue

        family_counts = code_hash_family_counts[code_digest]
        distinct_factory_ids = len(factory_counts)
        distinct_families = len(family_counts)
        duplicate_groups_by_family_count[distinct_families] += 1
        duplicate_excess_rows_within_factory_id += group_rows - distinct_factory_ids
        duplicate_excess_rows_across_instances_within_family += (
            distinct_factory_ids - distinct_families
        )
        duplicate_excess_rows_across_families += distinct_families - 1

        duplicate_code_groups.append(
            {
                "code_sha256": code_digest,
                "rows": group_rows,
                "excess_rows": group_rows - 1,
                "factory_id_count": distinct_factory_ids,
                "factory_id_sample": sorted(factory_counts)[:5],
                "family_counts": dict(sorted(family_counts.items())),
                "preview_path_sample": sorted(
                    code_hash_preview_paths.get(code_digest, set())
                )[:5],
                "unique_code_geo_sha256": len(
                    code_hash_code_geo_hashes.get(code_digest, set())
                ),
                "unique_caption_object_values": len(
                    code_hash_caption_object_values.get(code_digest, set())
                ),
                "unique_creation_caption_values": len(
                    code_hash_creation_caption_values.get(code_digest, set())
                ),
            }
        )
    duplicate_code_groups.sort(
        key=lambda group: (-cast(int, group["excess_rows"]), str(group["code_sha256"]))
    )
    factory_ids_per_family_distribution = Counter(
        len(factory_ids) for factory_ids in factory_ids_by_family.values()
    )
    rows_per_family_distribution = Counter(family_row_counts.values())
    rows_per_factory_id_distribution = Counter(factory_row_counts.values())
    complete_factory_plus_60_index_families: list[str] = []
    nonstandard_family_membership: list[dict[str, object]] = []
    factory_suffix_records = 0
    indexed_instance_records = 0
    other_factory_id_records = 0
    for family, factory_ids in sorted(factory_ids_by_family.items()):
        indexed_factory_ids = {
            factory_id
            for factory_id in factory_ids
            if FACTORY_INSTANCE_PATTERN.fullmatch(factory_id)
        }
        factory_suffix_id = f"{family}Factory"
        expected_factory_ids = {factory_suffix_id} | {
            f"{family}_{index:03d}" for index in range(60)
        }
        factory_suffix_records += factory_row_counts.get(factory_suffix_id, 0)
        indexed_instance_records += sum(
            factory_row_counts[factory_id] for factory_id in indexed_factory_ids
        )
        other_factory_id_records += sum(
            factory_row_counts[factory_id]
            for factory_id in factory_ids
            if factory_id != factory_suffix_id and factory_id not in indexed_factory_ids
        )
        if factory_ids == expected_factory_ids:
            complete_factory_plus_60_index_families.append(family)
        else:
            nonstandard_family_membership.append(
                {
                    "family": family,
                    "rows": family_row_counts[family],
                    "factory_ids": sorted(factory_ids),
                }
            )
    row_count_delta = row_count - expected_row_count
    fields_complete = not field_missing
    preview_coverage_complete = (
        preview_references > 0 and missing_preview_references == 0
    )
    source_file_text_comparison = {
        target_name: {
            "references": counts["references"],
            "ast_sampled_references": counts["ast_sampled_references"],
            "exact_content_matches": counts["exact_match"],
            "nonidentical_text": counts["nonidentical_text"],
            "ast_sampled_nonidentical_text": sum(
                counts[status]
                for status in (
                    "ast_equivalent",
                    "ast_mismatch",
                    "target_syntax_error",
                    "source_syntax_error",
                )
            ),
            "ast_equivalent_non_exact": counts["ast_equivalent"],
            "ast_mismatches": counts["ast_mismatch"],
            "target_syntax_errors": counts["target_syntax_error"],
            "source_syntax_errors": counts["source_syntax_error"],
            "missing_files": counts["missing_file"],
            "unreadable_files": counts["unreadable_file"],
            "invalid_paths": counts["invalid_path"],
            "problem_samples": source_target_problem_samples[target_name],
            "sampled_python_syntax_complete": counts["references"] > 0
            and counts["target_syntax_error"] == 0
            and counts["source_syntax_error"] == 0
            and counts["missing_file"] == 0
            and counts["unreadable_file"] == 0
            and counts["invalid_path"] == 0,
        }
        for target_name, counts in source_target_counts.items()
    }
    sampled_source_python_syntax_complete = all(
        cast(bool, comparison["sampled_python_syntax_complete"])
        for comparison in source_file_text_comparison.values()
    )
    return {
        "rows": row_count,
        "readme_expected_rows": expected_row_count,
        "row_count_delta": row_count_delta,
        "readme_row_count_matches": row_count_delta == 0,
        "required_columns": list(REQUIRED_COLUMNS),
        "rows_missing_or_empty_by_column": dict(sorted(field_missing.items())),
        "unique_nonempty_code_sha256": len(code_hash_counts),
        "duplicate_nonempty_code_rows": duplicate_code_rows,
        "unique_nonempty_code_geo_sha256": len(code_geo_hash_counts),
        "duplicate_nonempty_code_geo_rows": sum(
            count - 1 for count in code_geo_hash_counts.values()
        ),
        "source_columns": sorted(source_columns),
        "seed_column_present": "seed" in source_columns,
        "factory_lineage": {
            "factory_id_count": len(factory_row_counts),
            "normalized_family_count": len(family_row_counts),
            "normalization_rule": "strip a trailing 'Factory' or a trailing '_NNN' instance suffix",
            "factory_ids_per_family_distribution": {
                str(row_count): factory_count
                for row_count, factory_count in sorted(
                    factory_ids_per_family_distribution.items()
                )
            },
            "rows_per_family_distribution": {
                str(row_count): family_count
                for row_count, family_count in sorted(
                    rows_per_family_distribution.items()
                )
            },
            "rows_per_factory_id_distribution": {
                str(row_count): factory_id_count
                for row_count, factory_id_count in sorted(
                    rows_per_factory_id_distribution.items()
                )
            },
            "factory_suffix_record_count": factory_suffix_records,
            "indexed_instance_record_count": indexed_instance_records,
            "other_factory_id_record_count": other_factory_id_records,
            "complete_factory_plus_000_to_059_family_count": len(
                complete_factory_plus_60_index_families
            ),
            "complete_factory_plus_000_to_059_family_sample": complete_factory_plus_60_index_families[
                :10
            ],
            "nonstandard_family_membership": nonstandard_family_membership,
            "top_families_by_rows": [
                {"family": family, "rows": count}
                for family, count in family_row_counts.most_common(20)
            ],
        },
        "benchmark_family_name_overlap": audit_benchmark_family_name_overlap(
            family_row_counts.keys(),
            benchmark_root,
            code_hash_counts.keys(),
            code_geo_hash_counts.keys(),
            code_hash_factory_counts,
            code_geo_hash_factory_ids,
        ),
        "exact_code_duplicate_lineage": {
            "duplicate_code_groups": sum(duplicate_groups_by_family_count.values()),
            "groups_by_distinct_family_count": {
                str(family_count): group_count
                for family_count, group_count in sorted(
                    duplicate_groups_by_family_count.items()
                )
            },
            "duplicate_excess_rows_within_factory_id": duplicate_excess_rows_within_factory_id,
            "duplicate_excess_rows_across_instances_within_family": duplicate_excess_rows_across_instances_within_family,
            "duplicate_excess_rows_across_families": duplicate_excess_rows_across_families,
            "sample_groups": duplicate_code_groups[:DUPLICATE_GROUP_SAMPLE_LIMIT],
            "sample_limit": DUPLICATE_GROUP_SAMPLE_LIMIT,
        },
        "unique_preview_paths": len(preview_path_counts),
        "duplicate_preview_path_rows": duplicate_preview_rows,
        "preview_references": preview_references,
        "preview_files_found": preview_files_found,
        "missing_preview_references": missing_preview_references,
        "invalid_preview_paths": invalid_preview_paths,
        "missing_preview_path_samples": missing_preview_samples,
        "fields_complete": fields_complete,
        "preview_coverage_complete": preview_coverage_complete,
        "source_file_text_comparison": source_file_text_comparison,
        "ast_sample_fraction": ast_sample_fraction,
        "ast_sample_policy": (
            "Stable SHA-256 family sample; compare the <Family>Factory root and "
            "<Family>_000 instance when present. Other records receive text-only "
            "comparison."
        ),
        "sampled_source_python_syntax_complete": sampled_source_python_syntax_complete,
        "passed": fields_complete
        and preview_coverage_complete
        and row_count_delta == 0,
    }


def audit_parquet(
    parquet_path: Path,
    asset_root: Path,
    expected_row_count: int = DEFAULT_README_ROW_COUNT,
    ast_sample_fraction: float = DEFAULT_AST_SAMPLE_FRACTION,
    benchmark_root: Path | None = None,
) -> dict[str, object]:
    """Stream the selected fields from a Parquet file and audit all rows."""
    source = parquet.ParquetFile(parquet_path)
    available_columns = set(source.schema_arrow.names)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - available_columns)
    if missing_columns:
        raise ValueError(f"Parquet is missing required columns: {missing_columns}")

    def iter_records() -> Iterable[Mapping[str, object]]:
        for batch in source.iter_batches(
            batch_size=512,
            columns=list(REQUIRED_COLUMNS),
            use_threads=False,
        ):
            rows = cast(list[dict[str, object]], batch.to_pylist())
            yield from rows

    result = audit_records(
        iter_records(),
        asset_root,
        expected_row_count,
        ast_sample_fraction,
        benchmark_root,
    )
    result["parquet_path"] = str(parquet_path)
    result["parquet_size_bytes"] = parquet_path.stat().st_size
    result["asset_root"] = str(asset_root)
    result["source_columns"] = list(source.schema_arrow.names)
    result["seed_column_present"] = "seed" in available_columns
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@")
    parser.add_argument("parquet_path", type=Path, help="3DCode train Parquet file")
    parser.add_argument(
        "--asset-root",
        required=True,
        type=Path,
        help="Directory relative to which Parquet preview paths are resolved",
    )
    parser.add_argument(
        "--expected-rows",
        type=int,
        default=DEFAULT_README_ROW_COUNT,
        help="Expected row count from the pinned upstream documentation",
    )
    parser.add_argument(
        "--ast-sample-fraction",
        type=float,
        default=DEFAULT_AST_SAMPLE_FRACTION,
        help="Stable fraction of factory families for AST comparison (0 to 1)",
    )
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        help="Optional 3DCodeBench category directory; defaults to the sibling 3DCodeBench tree",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = audit_parquet(
        args.parquet_path,
        args.asset_root,
        args.expected_rows,
        args.ast_sample_fraction,
        args.benchmark_root,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
