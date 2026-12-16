"""LaTeX figure training data, pilot (data pipeline): teacher generation, not an
evaluation. Its eval_tikzpilot_* output prefix holds candidate training pairs,
not benchmark results.

FigCodeBench LaTeX references are 65% TikZ figures, 18% PGFPlots charts and
2% circuits, 70% of them standalone documents; the mixed-SFT replay has about 550
TikZ programs. The teacher (Claude Opus 5.5) sees one retained
VinciCoder-1.6M-SFT row outside the replay, the image and the program that
drew it (graphviz, Mermaid, TikZ, CircuiTikZ, Asymptote or matplotlib),
and writes a standalone LaTeX program for the same figure. Each program runs
only in sandbox, the way FigCodeBench's generating_latex.py runs LaTeX: xelatex
once, then page 1 at 300 dpi. The worker is
tricoder/eval/figcodebench_worker.py, the runtime the eval's.

A pair is the render (input) plus the program (target). score() records what
the offline filter (tricoder/data/translation/filter_pairs.py) needs:
whether the program compiled, whether the render is blank, whether the
document is closed, and rule breaks (another document class, file or shell
access). FigCodeBench is never read here; the offline filter dedups against it.

Data (from tricoder/data/translation/tikz_sources.py) lives in
tikz_pilot_20261016/: sources.jsonl and images.tar.
"""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path

from tricoder.eval.figcodebench import SANDBOX_RUNTIMES as FCB_RUNTIMES, code_of, FENCE
from tricoder.data.rplot_pilot import cases as pilot_cases, error_line, ink

NAME = "tikzpilot"
WORKER = Path(__file__).resolve().parents[1] / "eval" / "figcodebench_worker.py"
SAMPLING = {"max_tokens": 16384, "temperature": 0.0}
SANDBOX_RUNTIMES = {"latex": FCB_RUNTIMES["latex"]}
SANDBOX_TIMEOUTS = {"latex": 150}  # generating_latex.py: 120 s, then rasterizing
SANDBOX_BATCH = {"latex": 4}
LANGUAGES = ("latex",)
DATA = "tikz_pilot_20261016"
BLANK_INK = 0.002
SYSTEM = (
    "You are an expert LaTeX developer who draws figures with TikZ, PGFPlots "
    "and CircuiTikZ."
)
USER = (
    "This {language} program drew the figure in the image:\n\n"
    "```{fence}\n{code}\n```\n\n"
    "Write a LaTeX program that draws the same figure: the same shapes, "
    "layout, text, data, colors, line styles and arrows. It is compiled once "
    "as\nxelatex -interaction=nonstopmode program.tex\n"
    "and page 1 of the PDF is the figure.\n\n"
    "Requirements:\n"
    "1. Use \\documentclass[border=5pt]{{standalone}} and one tikzpicture "
    "(PGFPlots axis environments for charts, circuitikz for circuits). Load "
    "only the packages and TikZ libraries the program uses.\n"
    "2. Keep everything in the file: no \\input, \\include, \\includegraphics "
    "or data files (write plot data inline), and no shell escape.\n"
    "3. One xelatex run must give the final figure: no remember picture or "
    "overlay, no references to labels.\n"
    "4. Use the default fonts (no fontspec). Define colors with "
    "\\definecolor{{name}}{{HTML}}{{RRGGBB}} or use xcolor names.\n"
    "5. Write compact code: \\tikzset styles and \\foreach loops for repeated "
    "elements. Comments, if any, describe the figure; do not mention the "
    "original program or its language.\n\n"
    "Return only the LaTeX code, in one ```latex block."
)
CLASS = re.compile(r"\\documentclass\s*(?:\[[^\]]*\])?\s*\{([^}]*)\}")
IO = re.compile(
    # Not after a backslash: "\\include photos" is a line break, then text.
    r"(?<!\\)\\(input|include|includegraphics|lstinputlisting|verbatiminput|"
    r"write18|openin|openout|immediate\s*\\write)\b"
    # \addplot table {file.dat} and \pgfplotstableread{file.dat}; inline
    # tables hold rows instead of a file name.
    r"|\b(table|pgfplotstableread)\s*(?:\[[^\]]*\])?\s*"
    r"\{\s*[\w./-]+\.(?:dat|csv|txt|tsv)\s*\}"
)


def cases(root: Path) -> list[dict]:
    return pilot_cases(root, DATA)


def prompt(case: dict) -> dict:
    text = USER.format(
        language=case["language"], fence=case["fence"], code=case["code"].strip("\n")
    )
    return {"system": SYSTEM, "parts": [("image", case["png"]), ("text", text)]}


def programs(case: dict, completion: str) -> list[tuple[str, str]]:
    return [("latex", json.dumps({"mode": "latex", "code": code_of(completion)}))]


def violations(code: str) -> list[str]:
    """Rule breaks, with comments dropped (an unescaped % to the line end)."""
    code = re.sub(r"(?<!\\)%.*", "", code)
    found = {"io:" + (a or b) for a, b in IO.findall(code)}
    found |= {
        "class:" + name.strip()
        for name in CLASS.findall(code)
        if name.strip() != "standalone"
    }
    return sorted(found)


def score(case: dict, completion: str, results: list) -> dict:
    ((image, report),) = results
    code = code_of(completion)
    row = {
        "id": case["id"],
        "group": case["group"],
        "fenced": bool(FENCE.search(completion)),
        "closed": "\\end{document}" in code,
        "code_chars": len(code),
        "violations": violations(code),
        "executed": image is not None,
    }
    if image is None:
        error = report.get("error") if isinstance(report, dict) else report
        row["error"] = str(error)[-300:]
    else:
        row["size"] = list(image.size)
        row["ink"] = ink(image)
    row["candidate"] = (
        image is not None and not row["violations"] and row["ink"] >= BLANK_INK
    )
    return row


def aggregate(rows: list[dict]) -> dict:
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    return {
        "rows": len(rows),
        "fenced": sum(row["fenced"] for row in rows),
        "closed": sum(row["closed"] for row in rows),
        "executed": sum(row["executed"] for row in rows),
        "blank": sum(row.get("ink", 1) < BLANK_INK for row in rows),
        "rule_clean": sum(not row["violations"] for row in rows),
        "candidates": sum(row["candidate"] for row in rows),
        "candidates_by_group": {
            group: [sum(row["candidate"] for row in members), len(members)]
            for group, members in sorted(groups.items())
        },
        "violations": dict(
            collections.Counter(
                name for row in rows for name in row["violations"]
            ).most_common()
        ),
        "top_errors": dict(
            collections.Counter(
                error_line(row["error"]) for row in rows if "error" in row
            ).most_common(10)
        ),
    }
