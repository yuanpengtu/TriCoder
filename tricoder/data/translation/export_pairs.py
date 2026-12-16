"""Kept R plotting pairs (filter_pairs.py) as training rows, in the record
schema of the mixed-SFT replay manifest (3dcode_training_data_20261012,
schema_version 2): the R render is the user image, the fenced R program the
target. One of three instructions naming R is picked per row by id hash.
Comments that mention Python or its plotting libraries are dropped from the
target (clean()): the student sees only the chart, so "# same colors as in
Python" is translation residue. Comments do not change what the program draws.
With --language latex, the same for the LaTeX figure pilot
(tricoder/data/tikz_pilot.py): LaTeX instructions, group tikz_latex, and
latex_clean() for % comments that name the source program or its language.

Usage: python -m tricoder.data.translation.export_pairs --eval-dir DIR --pairs PAIRS_JSONL --label LABEL
  [--source SOURCE] [--language r|latex] --output DIR
DIR is the eval output the filter read (generations.jsonl, renders.tar);
LABEL names it in source_revision; SOURCE names the teacher (default: the
Qwen3-VL R pilot's, or Claude's for LaTeX). Writes OUTPUT/train.jsonl,
OUTPUT/validation.jsonl (the filter's dev split; the manifest Split has no
"dev") and OUTPUT/images.tar (<group>/<sample_id>.png). A row's group_id,
its lineage, is <group>:<source row>: each source row is its own lineage, so
no lineage is in both splits.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

from tricoder.data.schema import sample_identifier
from tricoder.eval.figcodebench import code_of

GROUP = "rplot_r"
SOURCE = "teacher:Qwen3-VL-235B-A22B-Instruct/rplot_pilot_20261014"
INSTRUCTIONS = (
    "You are an expert R developer. Write R code that reproduces the chart in "
    "the picture: the same chart type, data, text, colors, legend and layout.",
    "Please write the R code that redraws the given chart.",
    "Generate R code (base graphics or ggplot2) that reproduces this chart.",
)
LATEX_GROUP = "tikz_latex"
LATEX_SOURCE = "teacher:claude-opus-5-5/tikz_pilot_20261016"
LATEX_INSTRUCTIONS = (
    "You are an expert LaTeX developer. Write LaTeX code (TikZ or PGFPlots) "
    "that reproduces the figure in the picture: the same shapes, layout, text, "
    "data, colors and arrows.",
    "Please write the LaTeX code that redraws the given figure.",
    "Generate a standalone LaTeX document with TikZ that reproduces this figure.",
)


RESIDUE = re.compile(
    r"python|matplotlib|numpy|pandas|seaborn|\bplt\b|\bnp\.|\bsns\b", re.IGNORECASE
)
RAW_STRING = re.compile(r"\b[rR][\"'][-]*[(\[{]")
LATEX_RESIDUE = re.compile(
    r"python|matplotlib|numpy|pandas|seaborn|\bplt\b|graphviz|mermaid|asymptote|"
    r"(?:original|source) (?:program|code)",
    re.IGNORECASE,
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def comments(code: str) -> list[tuple[int, int]]:
    """(start, end) of each comment: a '#' outside any string, to the end of
    its line. Strings may span lines; R raw strings (r"(...)") are not parsed."""
    spans, i, quote = [], 0, None
    while i < len(code):
        char = code[i]
        if quote:
            if char == "\\":
                i += 1
            elif char == quote:
                quote = None
        elif char in "\"'`":
            quote = char
        elif char == "#":
            end = code.find("\n", i)
            end = len(code) if end < 0 else end
            spans.append((i, end))
            i = end
        i += 1
    return spans


def clean(code: str) -> str:
    """The program without comments matching RESIDUE: a comment-only line is
    dropped, a trailing comment cut. Programs with a raw string are kept as
    they are."""
    if RAW_STRING.search(code):
        return code
    for start, end in reversed(comments(code)):
        if not RESIDUE.search(code[start:end]):
            continue
        line = code.rfind("\n", 0, start) + 1
        if code[line:start].strip():
            code = code[:start].rstrip(" \t") + code[end:]
        else:
            code = code[:line] + code[end + 1 :]
    return code


def latex_clean(code: str) -> str:
    """The LaTeX program without % comments matching LATEX_RESIDUE: a
    comment-only line is dropped, a trailing comment cut (its % kept when it
    follows code directly, where it also ends the line without a space)."""
    lines = []
    for line in code.split("\n"):
        comment = re.search(r"(?<!\\)%.*", line)
        if comment and LATEX_RESIDUE.search(comment.group()):
            before = line[: comment.start()]
            if not before.strip():
                continue
            line = before if before[-1].isspace() else before + "%"
            line = line.rstrip(" \t")
        lines.append(line)
    return "\n".join(lines)


def record(
    row_id: str,
    completion: str,
    png: bytes,
    split: str,
    label: str,
    source: str = SOURCE,
    language: str = "r",
) -> dict:
    group, instructions, tidy = STYLES[language]
    sample_id = sample_identifier(source, label, row_id, "two_d_direct")
    path = f"{group}/{sample_id}.png"
    target = f"```{language}\n" + tidy(code_of(completion)).rstrip("\n") + "\n```"
    instruction = instructions[int(sample_id, 16) % len(instructions)]
    return {
        "content_hashes": {
            "image_sha256:" + path: sha256(png),
            "target_sha256": sha256(target.encode()),
        },
        "exclusion_reason": None,
        "factory_id": None,
        "group_id": f"{group}:{row_id}",
        "image_paths": [path],
        "messages": [
            {"image_paths": [path], "role": "user", "text": instruction},
            {"image_paths": [], "role": "assistant", "text": target},
        ],
        "official_test": False,
        "preprocessing_version": "1",
        "processor_revision": None,
        "sample_id": sample_id,
        "schema_version": 2,
        "seed": None,
        "source": source,
        "source_record_id": row_id,  # the source row it was translated from
        "source_revision": label,
        "split": split,
        "target_code": target,
        "target_language": language,
        "target_variant": "default",
        "task": "two_d_direct",
        "token_counts": None,
    }


# Per target language: group, instructions, comment cleanup.
STYLES = {
    "r": (GROUP, INSTRUCTIONS, clean),
    "latex": (LATEX_GROUP, LATEX_INSTRUCTIONS, latex_clean),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--source")
    parser.add_argument("--language", choices=sorted(STYLES), default="r")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source or {"r": SOURCE, "latex": LATEX_SOURCE}[args.language]
    args.output.mkdir(parents=True)

    def lines(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    generations = lines(args.eval_dir / "generations.jsonl")
    splits = {"train": [], "validation": []}
    with (
        tarfile.open(args.eval_dir / "renders.tar") as renders,
        tarfile.open(args.output / "images.tar", "w") as images,
    ):
        for pair in lines(args.pairs):
            if not pair["keep"]:
                continue
            generation = generations[pair["index"]]
            if generation["id"] != pair["id"]:
                raise ValueError("pairs and generations differ in rows")
            png = renders.extractfile(f"renders/{pair['index']:05d}_0.png").read()
            split = "validation" if pair["split"] == "dev" else "train"
            row = record(
                pair["id"],
                generation["completion"],
                png,
                split,
                args.label,
                source,
                args.language,
            )
            info = tarfile.TarInfo(row["image_paths"][0])
            info.size, info.mode = len(png), 0o644
            images.addfile(info, io.BytesIO(png))
            splits[split].append(row)
    for split, rows in splits.items():
        (args.output / f"{split}.jsonl").write_text(
            "".join(
                json.dumps(
                    {
                        "record": row,
                        "reference_render_sha256s": [],
                        "three_d_evidence": None,
                    },
                    sort_keys=True,
                )
                + "\n"
                for row in rows
            )
        )
    print(json.dumps({split: len(rows) for split, rows in splits.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
