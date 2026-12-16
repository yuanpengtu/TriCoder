"""Python chart dev problems (data pipeline): not an evaluation; no model
generates here. Each source program in pyplot_dev_20261017/ (unused
VinciCoder-1.6M-SFT chart2code rows, from reports/tikz_pilot_20261016/
build_sources.py) runs unchanged through the FigCodeBench worker in the
FigCodeBench Python sandbox runtime, the way FigCodeBench runs Python:
plt.show()/plt.savefig() removed, savefig at 300 dpi appended.

replay_renders.py --pilot tricoder.data.pyplot_dev records the renders and replays
them in a clean sandbox; filter_pairs.py keeps reproduced renders similar to
their source charts and drops FigCodeBench near-duplicates; export_rl.py
--language python writes the problems. A rule break is a program that reads
files, data sets or the network: its chart cannot be redrawn from the image.
"""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path

from tricoder.eval.figcodebench import SANDBOX_RUNTIMES as FCB_RUNTIMES, code_of, FENCE
from tricoder.data.rplot_pilot import cases as pilot_cases, error_line, ink

NAME = "pyplotdev"
WORKER = Path(__file__).resolve().parents[1] / "eval" / "figcodebench_worker.py"
SAMPLING = {"max_tokens": 16384, "temperature": 0.0}
SANDBOX_RUNTIMES = {"python": FCB_RUNTIMES["python"]}
SANDBOX_TIMEOUTS = {"python": 60}
SANDBOX_BATCH = {"python": 1}
LANGUAGES = ("python",)
DATA = "pyplot_dev_20261017"
BLANK_INK = 0.002
IO = re.compile(
    r"\b(open|read_csv|read_excel|read_json|read_table|loadtxt|genfromtxt|load|"
    r"load_dataset|imread|urlopen)\s*\(|\brequests\.|\bsubprocess\b|\bos\.system\b"
)


def cases(root: Path) -> list[dict]:
    return pilot_cases(root, DATA)


def prompt(case: dict) -> dict:
    """evaluate() builds items before generation, which replay_renders.py
    replaces with the source program: the item is only the source chart."""
    return {"parts": [("image", case["png"])]}


def programs(case: dict, completion: str) -> list[tuple[str, str]]:
    return [("python", json.dumps({"mode": "python", "code": code_of(completion)}))]


def violations(code: str) -> list[str]:
    """Rule breaks, with # comments dropped."""
    code = re.sub(r"#.*", "", code)
    return sorted(
        {
            "io:" + (match.group(1) or match.group(0).strip("."))
            for match in IO.finditer(code)
        }
    )


def score(case: dict, completion: str, results: list) -> dict:
    ((image, report),) = results
    code = code_of(completion)
    row = {
        "id": case["id"],
        "group": case["group"],
        "fenced": bool(FENCE.search(completion)),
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
    return {
        "rows": len(rows),
        "executed": sum(row["executed"] for row in rows),
        "blank": sum(row.get("ink", 1) < BLANK_INK for row in rows),
        "rule_clean": sum(not row["violations"] for row in rows),
        "candidates": sum(row["candidate"] for row in rows),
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
