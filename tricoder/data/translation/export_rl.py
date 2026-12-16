"""RL problem candidates (data pipeline; training lane selects them by pass@8).

- LaTeX: VinciCoder-1.6M-SFT LaTeX programs that neither the mixed-SFT replay nor
  the pilot uses (build_sources.py --groups/--exclude), rendered as they are in
  the FigCodeBench LaTeX sandbox runtime (replay_renders.py: R0, and R1 in clean
  state).
- R (--language r): R programs Claude wrote for unused chart2code charts
  (the R pilot's pipeline), rendered in the FigCodeBench R sandbox runtime (R1:
  R0 after the library() repair; R2 in clean state).
- Python (--language python; tricoder/data/pyplot_dev.py): unused
  chart2code matplotlib programs rendered unchanged in the FigCodeBench Python
  sandbox runtime (R0; R1 in clean state). The dev problems (python_dev/), and with
  --folder python_rl the RL candidates, from other rows.
All kept by filter_pairs.py (runs, no rule breaks, not blank, replay
pixel-identical, similar to the source image, no FigCodeBench overlap).

Rows are EasyR1 records: problem (the FigCodeBench user prompt with one
<image>), answer (the fenced program), images (its render, the reference)
and provenance. The system prompt is FigCodeBench's (tricoder.eval.figcodebench
SYSTEM with code_type LaTeX, R or Python). As in FigCodeBench's prompts, an R
problem names the program's library() lines and its set.seed() call, a Python
problem its seeding line.

Usage: python -m tricoder.data.translation.export_rl [--language r|python] [--folder NAME] --sources DIR
  --eval-dir RENDER_DIR --pairs PAIRS_JSONL --output DIR
RENDER_DIR is the filter's --eval-dir (LaTeX and Python: R0, R: R1). Writes
OUTPUT/problems.jsonl and OUTPUT/images.tar (tikz_rl/, r_rl/ or
python_dev/<id>.png, or NAME/<id>.png).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

from PIL import Image
from tricoder.eval.figcodebench import code_of, USER

LIBRARY = re.compile(r"^\s*(library\([^)]*\))", re.M)
SEED = re.compile(r"set\.seed\(\s*\d+\s*\)")
PYTHON_SEED = re.compile(
    r"^[ \t]*((?:\w+\s*=\s*)?(?:np\.|numpy\.)?random\."
    r"(?:seed|default_rng|RandomState)\([^)\n]*\))",
    re.M,
)
LANGUAGES = {  # code_type, folder
    "latex": ("LaTeX", "tikz_rl"),
    "r": ("R", "r_rl"),
    "python": ("Python", "python_dev"),
}


def lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def auxinfo(code: str, language: str = "r") -> tuple[str, str]:
    """A program's packages and seed, as FigCodeBench's prompts give them: R
    names its library() lines and set.seed() call, Python its seeding line
    (np.random.seed(42), rng = np.random.default_rng(7)) and no packages."""
    if language == "latex":
        return ("Not applicable",) * 2
    if language == "python":
        return "Not applicable", (PYTHON_SEED.findall(code) or ["Not found"])[0]
    packages = ", ".join(dict.fromkeys(LIBRARY.findall(code))) or "Not applicable"
    return packages, (SEED.findall(code) or ["Not found"])[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=LANGUAGES, default="latex")
    parser.add_argument("--folder", help="image folder (default: the language's)")
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = lines(args.sources / "sources.jsonl")
    generations = lines(args.eval_dir / "generations.jsonl")
    pairs = lines(args.pairs)
    ids = [row["id"] for row in sources]
    if ids != [row["id"] for row in generations] or ids != [row["id"] for row in pairs]:
        raise ValueError("sources, generations and pairs differ")
    code_type, folder = LANGUAGES[args.language]
    folder = args.folder or folder
    args.output.mkdir(parents=True)
    kept = 0
    with (
        tarfile.open(args.eval_dir / "renders.tar") as renders,
        tarfile.open(args.output / "images.tar", "w") as images,
        (args.output / "problems.jsonl").open("w") as stream,
    ):
        for i, (source, generation, pair) in enumerate(
            zip(sources, generations, pairs)
        ):
            if not pair["keep"]:
                continue
            png = renders.extractfile(f"renders/{i:05d}_0.png").read()
            width, height = Image.open(io.BytesIO(png)).size
            name = f"{folder}/{source['id']}.png"
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(png), 0o644
            images.addfile(info, io.BytesIO(png))
            code = code_of(generation["completion"]).rstrip("\n")
            packages, seed = auxinfo(code, args.language)
            text = USER.format(
                code_type=code_type,
                width=width,
                height=height,
                packages=packages,
                datasets="Not applicable",
                seed=seed,
            )
            row = {
                "problem": "<image>" + text,
                "answer": f"```{args.language}\n{code}\n```",
                "images": [name],
                "id": source["id"],
                "group": source["group"],
                "source": source["source"],
                "source_record_id": source["source_record_id"],
                "image_sha256": hashlib.sha256(png).hexdigest(),
                "source_image_sha256": source["image_sha256"],
                "similarity": pair["similarity"],
                "figcodebench_nearest": pair["fcb"],
            }
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            kept += 1
    print(json.dumps({"rows": len(sources), "kept": kept}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
