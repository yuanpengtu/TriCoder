"""R plotting training data, pilot (data pipeline): teacher generation, not an
evaluation. Its eval_rplotpilot_* output prefix holds candidate training pairs,
not benchmark results.

The teacher (Qwen3-VL-235B-A22B-Instruct, launched as model qwen3vl235b,
greedy decoding) sees one retained VinciCoder-1.6M-SFT chart2code row: the
chart and the Python program that drew it. It writes an R program for the same
chart. Each program runs only in sandbox, the way FigCodeBench's generating_R.py
runs R: png at 8 x 6 in and 300 dpi, source(print.eval=TRUE), dev.off(). The
worker is tricoder/eval/figcodebench_worker.py. The R runtime is the eval's
(20261015T0315). Earlier runtimes drew every generic font family in a single
monospace font.

A pair is the render (input) plus the program (target). score() records what
the offline filter (tricoder/data/translation/filter_pairs.py) needs:
- whether the program executed;
- whether the render is blank;
- rule breaks: file devices, packages outside the allowlist, file or network
  I/O.
FigCodeBench is never read here; the offline filter dedups against it.

Data (from tricoder/data/translation/rplot_sources.py) lives in
rplot_pilot_20261014/: sources.jsonl and images.tar. They hold 2,000
chart2code rows of the mixed-SFT replay manifest, sampled with a fixed seed, or,
for the scale-up, the other 8,326.

Prompt rules 1-2 and 4-6 beyond the pilot's come from its failures: unloaded
packages, 3D packages, column names with spaces, matplotlib color names,
ggplot2 4.0 checks, and ggrepel labels that move without a seed.

Sources marked "ggplot2" get USER_GGPLOT2 (the v3 regeneration, 2026-10-16):
ggplot2 for 2D charts, and the library() lines before set.seed(42).
FigCodeBench R references are 90% ggplot2 and 90% open with library(); a
retrain on Claude rows that were half base graphics, opening with set.seed(42)
and no library() line, called ggplot() without loading ggplot2 in 394 of 746
ggplot answers.
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
import tarfile
from pathlib import Path

from tricoder.eval.figcodebench import code_of, FENCE

NAME = "rplotpilot"
WORKER = Path(__file__).resolve().parents[1] / "eval" / "figcodebench_worker.py"
SAMPLING = {"max_tokens": 8192, "temperature": 0.0}
RUNTIMES = "store://tricoder/"
SANDBOX_RUNTIMES = {
    "R": (
        RUNTIMES + "sandbox_runtime_x86_figcodebench_r_20261015T0315/runtime.tar.gz",
        "13445d6c3df3c5f709cea866029f165ebf56bff332fd969a4befb2dd66574903",
    )
}
SANDBOX_TIMEOUTS = {"R": 60}  # generating_R.py
SANDBOX_BATCH = {"R": 4}
LANGUAGES = ("R",)
DATA = "rplot_pilot_20261014"
PACKAGES = (
    "ggplot2",
    "lattice",
    "scales",
    "RColorBrewer",
    "viridis",
    "gridExtra",
    "patchwork",
    "dplyr",
    "tidyr",
    "reshape2",
    "ggrepel",
)
# Base R packages need no allowlist entry; viridisLite is viridis's own palette
# package.
BASE = {
    "base",
    "datasets",
    "graphics",
    "grDevices",
    "grid",
    "methods",
    "splines",
    "stats",
    "utils",
    "viridisLite",
}
BLANK_INK = 0.002
SYSTEM = "You are an expert R developer who reproduces charts with R code."
USER = (
    "This Python program drew the chart in the image:\n\n"
    "```python\n{code}\n```\n\n"
    "Write an R program that draws the same chart: the same chart type, data, "
    "text, colors, legend and layout. It runs as\n"
    "Rscript -e \"png('chart.png', width=8, height=6, units='in', res=300); "
    "source('program.R', print.eval=TRUE); dev.off()\"\n\n"
    "Requirements:\n"
    "1. Use base R graphics, or only these packages: {packages}. Load each "
    "package you use with library() at the top. For 3D charts use persp() or "
    "lattice's cloud() and wireframe(); rgl, scatterplot3d and plot3D are not "
    "allowed.\n"
    "2. Keep all data in the program; read no files and use no network. Give "
    "data frame columns syntactic names (letters, digits, dots, underscores) "
    "and put display text in labels.\n"
    "3. Draw on the open device. Do not open, close or save to a device (no "
    "png(), pdf(), ggsave() or dev.off()). Print a ggplot, e.g. end with "
    "print(p).\n"
    "4. Call set.seed(42) first. Where the Python program draws random "
    "numbers, draw data of the same shape.\n"
    "5. Write colors as R color names or hex codes; matplotlib names such as "
    "teal, lime, olive, silver, aqua, fuchsia and tab:blue are not R colors.\n"
    "6. The runtime has ggplot2 4.0: set line width with linewidth, not size; "
    'element_text(face = ) takes "plain", "bold", "italic" or "bold.italic". '
    "For lines over a discrete x axis, map group (group = 1 for one series).\n\n"
    "Return only the R code, in one ```r block."
)
USER_GGPLOT2 = USER.replace(
    "1. Use base R graphics, or only these packages: {packages}.",
    "1. Draw 2D charts with ggplot2 (3D charts as below); other packages only "
    "from: {packages}.",
).replace(
    "4. Call set.seed(42) first.",
    "4. Start with the library() lines, then call set.seed(42).",
)
DEVICE = re.compile(
    r"\b(png|jpeg|bmp|tiff|pdf|svg|cairo_pdf|cairo_ps|postscript|ggsave|"
    r"dev\.(?:off|new|copy|print)|graphics\.off|savePlot|x11|X11|quartz|windows)"
    r"\s*\("
)
# read.table(text = "...") and friends read inline data, not a file.
IO = re.compile(
    r"\b(read\.(?:csv2?|table|delim)(?!\s*\([^)]*?\btext\s*=)|read_csv|fread|"
    r"readRDS|readLines|load|scan|"
    r"file|url|download\.file|source|system2?|install\.packages|"
    r"write\.(?:csv2?|table)|writeLines|saveRDS|sink|unlink)\s*\("
)
LOAD = re.compile(
    r"\b(?:library|require|requireNamespace|loadNamespace)\s*\(\s*[\"']?"
    r"([A-Za-z][\w.]*)"
)
NAMESPACE = re.compile(r"\b([A-Za-z][\w.]*):::?")
# Failed programs often call an allowlisted package's functions without loading
# it; repair() adds the missing library() line (a deterministic fix, no model).
LOADERS = {
    "tidyr": (
        "pivot_longer pivot_wider gather spread separate unite unnest nest "
        "complete drop_na replace_na expand_grid"
    ),
    "dplyr": (
        "mutate select arrange group_by summarise summarize left_join inner_join "
        "full_join bind_rows case_when rename distinct pull across if_else"
    ),
    "grid": (
        "textGrob grid.text gpar grid.draw rectGrob linesGrob pointsGrob "
        "segmentsGrob viewport pushViewport popViewport grid.newpage grobTree"
    ),
    "scales": "percent comma dollar label_percent label_comma rescale hue_pal",
    "RColorBrewer": "brewer.pal",
    "gridExtra": "grid.arrange arrangeGrob tableGrob",
    "ggrepel": "geom_text_repel geom_label_repel",
    "reshape2": "melt dcast",
    "patchwork": "plot_layout plot_annotation wrap_plots",
    "lattice": "xyplot barchart bwplot dotplot levelplot cloud wireframe",
}
PIPE_PACKAGES = {"dplyr", "tidyr", "magrittr"}


def cases(root: Path, data_dir: str = DATA) -> list[dict]:
    data = root / data_dir
    with tarfile.open(data / "images.tar") as archive:
        images = {
            member.name: archive.extractfile(member).read()
            for member in archive
            if member.isfile()
        }
    out = []
    for line in (data / "sources.jsonl").read_text().splitlines():
        row = json.loads(line)
        png = images[row["image_name"]]
        if hashlib.sha256(png).hexdigest() != row["image_sha256"]:
            raise ValueError("source image differs from its row: " + row["id"])
        out.append({**row, "png": png})
    return out


def prompt(case: dict) -> dict:
    template = USER_GGPLOT2 if case.get("ggplot2") else USER
    text = template.format(code=case["code"].strip("\n"), packages=", ".join(PACKAGES))
    return {"system": SYSTEM, "parts": [("image", case["png"]), ("text", text)]}


def programs(case: dict, completion: str) -> list[tuple[str, str]]:
    return [("R", json.dumps({"mode": "R", "code": code_of(completion)}))]


def violations(code: str) -> list[str]:
    """Rule breaks, with comments dropped. A '#' inside a string also cuts the
    rest of its line; anything missed there still shows up in execution."""
    code = re.sub(r"#.*", "", code)
    found = {"device:" + name for name in DEVICE.findall(code)}
    found |= {"io:" + name for name in IO.findall(code)}
    found |= {
        "package:" + name
        for name in LOAD.findall(code) + NAMESPACE.findall(code)
        if name not in PACKAGES and name not in BASE
    }
    return sorted(found)


def repair(code: str) -> str | None:
    """The program with library() lines added for allowlisted packages whose
    functions it calls unloaded (or uses %>% with none of dplyr, tidyr,
    magrittr loaded); None when nothing is missing."""
    bare = re.sub(r"#.*", "", code)
    loaded = set(LOAD.findall(bare))
    missing = [
        package
        for package, names in LOADERS.items()
        if package not in loaded
        and any(
            re.search(r"(?<![:\w.])" + re.escape(name) + r"\s*\(", bare)
            for name in names.split()
        )
    ]
    if "%>%" in bare and not (loaded | set(missing)) & PIPE_PACKAGES:
        missing.append("dplyr")
    if not missing:
        return None
    return "".join(f"library({package})\n" for package in missing) + code


def ink(image) -> float:
    """Share of pixels below near-white (L < 250) on a 512 px thumbnail."""
    small = image.convert("L")
    small.thumbnail((512, 512))
    histogram = small.histogram()
    return round(sum(histogram[:250]) / sum(histogram), 5)


def error_line(error: str) -> str:
    lines = [line.strip() for line in error.splitlines() if line.strip()] or [""]
    return next((line for line in lines if line.startswith("Error")), lines[-1])[:80]


def score(case: dict, completion: str, results: list) -> dict:
    ((image, report),) = results
    code = code_of(completion)
    row = {
        "id": case["id"],
        "fenced": bool(FENCE.search(completion)),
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
    return {
        "rows": len(rows),
        "fenced": sum(row["fenced"] for row in rows),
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
