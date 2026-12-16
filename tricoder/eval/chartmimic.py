# Portions adapted from ChartMimic (github.com/ChartMimic/ChartMimic, rev 92ba5b97) and
# VLMEvalKit (github.com/open-compass/VLMEvalKit), Apache License 2.0. See THIRD_PARTY_LICENSES.md.
"""ChartMimic Direct Mimic v2 (dataset-iclr direct_600 / direct_1800): official
Exec and low-level scores; the High-L judge inputs are saved, not judged.

ChartMimic/ChartMimic@92ba5b97 (Apache-2.0) on ChartMimic/ChartMimic@0c46ca51
dataset-iclr.tar.gz, whose direct_600 (testmini, the default) and direct_1800
(test) directories are VLMEvalKit's ChartMimic_v2_direct_600/_1800; pick one
with VINCICODER_CHARTMIMIC_SPLIT=600|1800 (dev: a non-test dev set packed in
the direct_600 layout). Cases are the sorted ground-truth programs and their
120 dpi PNGs (Chart2CodeDataset).

Generation follows eval_configs/direct_generation.yaml: DirectAgent sends one
user turn [instruction, image] with the DirectAgent/gpt-4-vision-preview.json
instruction formatted with the case's figsize from the repository's
dimentions_info.jsonl (pandas floats, so "(7.0, 5.0)"); greedy, at most 4096
new tokens (the gpt-4o entry; paper App. F.1). code_checker.py takes the first
```python block.

Scoring (scripts/direct_mimic/get_results.ipynb, filter_type "code_pass"):
Exec is the share of responses whose checker program wrote its PDF; Text,
Layout, Type and Color are code4evaluation's F1 on code_interpreter.py's
program, summed over executed rows and divided by all rows; Low-L is their
mean. Two programs run per case in sandbox (chartmimic_worker.py):
the response (checker, instrumented runs, judge render) and the ground truth
(instrumented runs). The four _calculate_metrics methods below are verbatim,
except that the color permutation search (factorial, in a process pool) is
solved as the equivalent optimal assignment, and that, as in VLMEvalKit, each
row uses fresh evaluators and an evaluator that raises keeps the metrics it
had (the official worker reuses evaluators across rows, so an empty chart-type
log repeats the previous row's scores, and a raise ends that worker). The
color suffix's filter_color (needs colormath, which sandbox lacks) runs here on
the exact list the instrumented program wrote. Official nondeterminism kept:
that list is set-ordered under Python's per-process string hashing, so the
greedy filter of a chart with more than 10 colors varies run to run (scoring
every direct_600 ground truth against itself in sandbox gave Exec, Layout and Type
100, Text 98.8 (7 charts without non-tick text score 0) and Color 98.8 (the 23
charts above 10 colors, plus 2 box charts with no logged color)).

High-L (GPT-4o in the paper) needs a separate judge job: JUDGE_PROMPT is
GPT4EvaluationAgent's instruction, judge_parts() its message order, and
judge_score() VLMEvalKit's extract_gpt_score (the official repository ships
no parser). Its inputs are the dataset PNG (`reference_image` in the archive)
and renders/{index:05d}_0.png, the 350 dpi pdf2image render of the
response's PDF; the official High-L averages the score over executed rows with
a non-blank render (blank()), divided by all rows. The render needs poppler in
the sandbox runtime (absent from the Python runtime: no renders, row `render`
"missing_poppler"); VINCICODER_CHARTMIMIC_RENDER_FALLBACK=pymupdf rasterizes
the same PDF with PyMuPDF instead, labelled "pymupdf" in every row.
"""

from __future__ import annotations

import base64
import copy
import functools
import hashlib
import json
import os
import re
import tarfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

NAME = "chartmimic"
WORKER = Path(__file__).with_name("chartmimic_worker.py")
SAMPLING = {"max_tokens": 4096, "temperature": 0.0}
SCORE_IN_PROCESSES = True  # colormath CIEDE2000 on every color pair
ARCHIVE = "ChartMimic/dataset-iclr.tar.gz"
# ChartMimic/ChartMimic@92ba5b97 dimentions_info.jsonl (figsize per case id).
DIMENSIONS = "ChartMimic/dimentions_info.jsonl"
DIMENSIONS_SHA256 = "440b9749e4ce042a06b78b7ca5086ab32c322bc869b4878b4b47cd0a75c6031d"
# dev: the data pipeline's 300 held-out chart2code_1 rows (P0-D3) in the direct_600
# layout, with their own figsizes.
DEV_DIMENSIONS_SHA256 = (
    "8e16d8fcacaa7242a1de2e150235f06a9a88ed6286ac4631e0797eb801f64734"
)
# interv: the evaluation harness's A2 input-intervention set (11-06), 50 dev programs and
# their one-value-x1.5 versions in the same layout, with their own figsizes.
INTERV_DIMENSIONS_SHA256 = (
    "50980bd42777b5a7a2c559ca18c2a460563f7052c6e727be0367905be592653a"
)
SPLITS = {
    "600": "direct_600",
    "1800": "direct_1800",
    "dev": "direct_600",
    "interv": "direct_600",
}
CASES = {"600": 600, "1800": 1800, "dev": 300, "interv": 100}
DEFAULT_SPLIT = "600"
MEMBER = re.compile(r"\./(direct_600|direct_1800)/([A-Za-z0-9]+_[0-9]+)\.(py|png)")
KEYS = ("text", "layout", "chart_type", "color")
# Verbatim chart2code/prompts/DirectAgent/gpt-4-vision-preview.json instruction.
INSTRUCTION = (
    "You are an expert Python developer who specializes in writing matplotlib "
    "code based on a given picture. I found a very nice picture in a STEM paper, "
    "but there is no corresponding source code available. I need your help to "
    "generate the Python code that can reproduce the picture based on the "
    "picture I provide.\nNote that it is necessary to use figsize=({width}, "
    "{height}) to set the image size to match the original size.\nNow, please "
    "give me the matplotlib code that reproduces the picture below."
)
# Verbatim chart2code/prompts/GPT4EvaluationAgent/gpt-4-vision-preview.json
# instruction (identical to VLMEvalKit's high_level_eval_prompt).
JUDGE_PROMPT = (
    "You are an excellent judge at evaluating visualization chart plots. The "
    "first image (reference image) is created using ground truth matplotlib "
    "code, and the second image (AI-generated image) is created using matplotlib "
    "code generated by an AI assistant. Your task is to score how well the "
    "AI-generated plot matches the ground truth plot.\n\n### Scoring "
    "Methodology:\nThe AI-generated image's score is based on the following "
    "criteria, totaling a score out of 100 points:\n\n1. **Chart Types (20 "
    "points)** Does the AI-generated image include all chart types present in "
    "the reference image (e.g., line charts, bar charts, etc.)?\n2. **Layout "
    "(10 points)** Does the arrangement of subplots in the AI-generated image "
    "match the reference image (e.g., number of rows and columns)?\n3. **Text "
    "Content (20 points)** Does the AI-generated image include all text from "
    "the reference image (e.g., titles, annotations, axis labels), excluding "
    "axis tick labels?\n4. **Data (20 points)** How accurately do the data "
    "trends in the AI-generated image resemble those in the original image and "
    "is the number of data groups the same as in the reference image?\n5. "
    "**Style (20 points)** Does the AI-generated image match the original in "
    "terms of colors (line colors, fill colors, etc.), marker types (point "
    "shapes, line styles, etc.), legends, grids, and other stylistic details?"
    "\n6. **Clarity (10 points)** Is the AI-generated image clear and free of "
    "overlapping elements?\n\n### Evaluation:\nCompare the two images head to "
    "head and provide a detailed assessment. Use the following format for your "
    "response:\n\n\n---\n\nComments:\n- Chart Types: ${your comment and "
    "subscore}\n- Layout: ${your comment and subscore}\n- Text Content: ${your "
    "comment and subscore}\n- Data: ${your comment and subscore}\n- Style: "
    "${your comment and subscore}\n- Clarity: ${your comment and subscore}\n\n"
    "Score: ${your final score out of 100}\n\n---\n\nPlease use the above "
    "format to ensure the evaluation is clear and comprehensive.\n"
)


def split_name() -> str:
    split = os.environ.get("VINCICODER_CHARTMIMIC_SPLIT", DEFAULT_SPLIT)
    if split not in SPLITS:
        raise ValueError("VINCICODER_CHARTMIMIC_SPLIT must be 600, 1800, dev or interv")
    return split


def cases(root: Path) -> list[dict]:
    split = split_name()
    blob = (root / DIMENSIONS).read_bytes()
    expected = {"dev": DEV_DIMENSIONS_SHA256, "interv": INTERV_DIMENSIONS_SHA256}.get(
        split, DIMENSIONS_SHA256
    )
    if hashlib.sha256(blob).hexdigest() != expected:
        raise ValueError(f"dimentions_info.jsonl differs from the {split} pin")
    sizes = {
        row["idx"]: (row["width"], row["height"])
        for row in map(json.loads, blob.decode().splitlines())
    }
    files = {}
    with tarfile.open(root / ARCHIVE, "r:gz") as archive:
        for member in archive:
            match = MEMBER.fullmatch(member.name)
            if member.isfile() and match and match[1] == SPLITS[split]:
                files[match[2], match[3]] = archive.extractfile(member).read()
    names = sorted({name for name, _ in files}, key=lambda name: name + ".pdf")
    if len(names) != CASES[split] or len(files) != 2 * len(names):
        raise ValueError(f"{split} needs {CASES[split]} program/PNG pairs")
    return [
        {
            "id": name,
            "split": split,
            "index": index,
            "image": files[name, "png"],
            "code": files[name, "py"].decode(),
            "width": sizes[name][0],
            "height": sizes[name][1],
        }
        for index, name in enumerate(names)
    ]


def prompt(case: dict) -> dict:
    """DirectAgent._constract_conversation: the text, then the image."""
    text = INSTRUCTION.format(height=case["height"], width=case["width"])
    return {"parts": [("text", text), ("image", case["image"])]}


def extract_code(completion: str) -> str | None:
    """code_checker.py extract_code: the first ```python block (None if absent)."""
    code = re.findall(r"```python(.*?)```", completion, re.DOTALL)
    return code[0] if code else None


def programs(case: dict, completion: str) -> list[tuple[str, str]]:
    split = SPLITS[case["split"]]
    return [
        (
            "python",
            json.dumps(
                {
                    "mode": "generated",
                    "name": case["id"],
                    "split": split,
                    "code": extract_code(completion),
                    # Opt-in labelled substitute when the runtime lacks poppler.
                    "render_fallback": os.environ.get(
                        "VINCICODER_CHARTMIMIC_RENDER_FALLBACK"
                    ),
                }
            ),
        ),
        (
            "python",
            json.dumps(
                {
                    "mode": "reference",
                    "name": case["id"],
                    "split": split,
                    "code": case["code"],
                }
            ),
        ),
    ]


def prepare(root: Path) -> None:
    """Fail before generation unless the scorer and its inputs exist."""
    import colormath.color_diff  # noqa: F401
    import scipy.optimize  # noqa: F401

    for path in (root / ARCHIVE, root / DIMENSIONS):
        if not path.is_file():
            raise FileNotFoundError(f"ChartMimic input missing: {path}")


# chart2code/utils/evaluator/color_utils.py, verbatim but for VLMEvalKit's lazy
# colormath imports; calculate_similarity_single is memoized (pure function).
# This is a patch for color map, which is not updated for newer version of numpy
def patch_asscalar(a):
    return a.item()


def hex_to_rgb(hex_color):
    hex_color = hex_color.lstrip("#")
    return tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))


def rgb_to_lab(rgb):
    """
    Convert an RGB color to Lab color space.
    RGB values should be in the range [0, 255].
    """
    import numpy as np
    from colormath.color_conversions import convert_color
    from colormath.color_objects import LabColor, sRGBColor

    setattr(np, "asscalar", patch_asscalar)  # noqa: B010 -- verbatim
    # Create an sRGBColor object from RGB values
    rgb_color = sRGBColor(rgb[0], rgb[1], rgb[2], is_upscaled=True)

    # Convert to Lab color space
    lab_color = convert_color(rgb_color, LabColor)

    return lab_color


def calculate_similarity_single(c1, c2):
    if c1.startswith("#") and c2.startswith("#"):
        # c1 = rgb2lab(np.array([hex_to_rgb(c1)]))
        # c2 = rgb2lab(np.array([hex_to_rgb(c2)]))
        c1 = hex_to_rgb(c1)
        c2 = hex_to_rgb(c2)
        lab1 = rgb_to_lab(c1)
        lab2 = rgb_to_lab(c2)
        # return max(0, 1 - deltaE_cie76(c1, c2)[0] / 100)
        from colormath.color_diff import delta_e_cie2000

        return max(0, 1 - (delta_e_cie2000(lab1, lab2) / 100))
    elif not c1.startswith("#") and not c2.startswith("#"):
        return 1 if c1 == c2 else 0
    else:
        return 0


calculate_similarity_single = functools.lru_cache(maxsize=None)(
    calculate_similarity_single
)


def filter_color(color_list):
    filtered_color_list = []
    len_color_list = len(color_list)
    for i in range(len_color_list):
        if i != 0:
            put_in = True
            for item in filtered_color_list:
                similarity = calculate_similarity_single(
                    color_list[i].split("--")[1], item.split("--")[1]
                )
                if similarity > 0.7:
                    put_in = False
                    break
            if put_in:
                filtered_color_list.append(color_list[i])
        else:
            filtered_color_list.append(color_list[i])
    # print("Filtered color list: ", filtered_color_list)
    return filtered_color_list


def group_color(color_list):
    color_dict = {}

    for color in color_list:
        chart_type = color.split("--")[0]
        color = color.split("--")[1]

        if chart_type not in color_dict:
            color_dict[chart_type] = [color]
        else:
            color_dict[chart_type].append(color)

    return color_dict


def best_assignment(shorter, longer):
    """max over permutations(longer, len(shorter)) of the summed similarity of
    zip(shorter, perm): an optimal assignment, summed in `shorter` order."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    matrix = [[calculate_similarity_single(c1, c2) for c2 in longer] for c1 in shorter]
    rows, columns = linear_sum_assignment(np.array(matrix, dtype=float), maximize=True)
    return sum(matrix[row][column] for row, column in zip(rows, columns))


# text_evaluator.py TextEvaluator: __init__ and _calculate_metrics, verbatim
# (_log_texts runs in sandbox).
class TextEvaluator:
    def __init__(self, use_position=False, use_axs=True) -> None:
        self.metrics = {"precision": 0, "recall": 0, "f1": 0}
        self.use_position = use_position
        self.use_axs = use_axs

    def _calculate_metrics(
        self, generation_texts: List[Tuple], golden_texts: List[Tuple]
    ):
        """
        Calculate the metrics

        Args:
            - generation_texts: List of tuples of texts, [(x, y, x_rel, y_rel, text), ...]
            - golden_texts: List of tuples of texts, [(x, y, x_rel, y_rel, text), ...]
        """
        if len(generation_texts) == 0 or len(golden_texts) == 0:
            self.metrics["precision"] = 0
            self.metrics["recall"] = 0
            self.metrics["f1"] = 0
            return

        len_generation = len(generation_texts)
        len_golden = len(golden_texts)

        if self.use_position == False:  # noqa: E712
            generation_texts = [t[-1] for t in generation_texts]
            golden_texts = [t[-1] for t in golden_texts]

            n_correct = 0
            for t in golden_texts:
                if t in generation_texts:
                    n_correct += 1
                    generation_texts.remove(t)

        else:
            generation_texts = [t[2:] for t in generation_texts]
            golden_texts = [t[2:] for t in golden_texts]

            n_correct = 0
            for t1 in golden_texts:
                for t2 in generation_texts:
                    # text must be equal, but x_rel and y_rel can be in a range
                    if (
                        t1[-1] == t2[-1]
                        and abs(t1[0] - t2[0]) <= 10
                        and abs(t1[1] - t2[1]) <= 10
                    ):
                        # print("matched:", t2)
                        n_correct += 1
                        generation_texts.remove(t2)
                        break

        self.metrics["precision"] = n_correct / len_generation
        self.metrics["recall"] = n_correct / len_golden
        if self.metrics["precision"] + self.metrics["recall"] == 0:
            self.metrics["f1"] = 0
        else:
            self.metrics["f1"] = (
                2
                * self.metrics["precision"]
                * self.metrics["recall"]
                / (self.metrics["precision"] + self.metrics["recall"])
            )

        return


# chart_type_evaluator.py ChartTypeEvaluator: __init__ and _calculate_metrics.
class ChartTypeEvaluator:
    def __init__(self):
        self.metrics = {"precision": 0, "recall": 0, "f1": 0}

    def _calculate_metrics(
        self,
        generation_chart_types: Dict[str, int],
        golden_chart_types: Dict[str, int],
    ):
        """
        Calculate precision, recall, and f1 score of the chart types.

        Args:
            - generation_chart_types: Dict[str, int]
                - key: chart type
                - value: number of times the chart type is called
            - golden_chart_types: Dict[str, int]
                - key: chart type
                - value: number of times the chart type is called
        """
        if len(generation_chart_types) == 0:
            return

        n_correct = 0
        total = sum(generation_chart_types.values())

        for chart_type, count in generation_chart_types.items():
            if chart_type in golden_chart_types:
                n_correct += min(count, golden_chart_types[chart_type])

        self.metrics["precision"] = n_correct / total
        try:
            self.metrics["recall"] = n_correct / sum(golden_chart_types.values())
        except:  # noqa: B001, E722 -- verbatim
            print("<<<<<<<<<<<<<<<<<<<<golden_code_file", self.golden_code_file)
        if self.metrics["precision"] + self.metrics["recall"] == 0:
            self.metrics["f1"] = 0
        else:
            self.metrics["f1"] = (
                2
                * self.metrics["precision"]
                * self.metrics["recall"]
                / (self.metrics["precision"] + self.metrics["recall"])
            )
        return


# color_evaluator.py ColorEvaluator: __init__ and _calculate_metrics, verbatim
# but for calculate_similarity_parallel (best_assignment; the unused
# calculate_similarity_serial and debug prints dropped).
class ColorEvaluator:
    def __init__(self) -> None:
        self.metrics = {"precision": 0, "recall": 0, "f1": 0}

    def _calculate_metrics(
        self, generation_colors: List[Tuple], golden_colors: List[Tuple]
    ):
        generation_colors = list(generation_colors)
        golden_colors = list(golden_colors)

        group_generation_colors = group_color(generation_colors)
        group_golden_colors = group_color(golden_colors)

        def calculate_similarity_parallel(lst1, lst2):
            if len(lst1) == 0 or len(lst2) == 0:
                return 0

            shorter, longer = (lst1, lst2) if len(lst1) <= len(lst2) else (lst2, lst1)
            return best_assignment(shorter, longer)

        # merge keys in group_generation_colors and group_golden_colors
        merged_color_group = list(
            set(list(group_generation_colors.keys()) + list(group_golden_colors.keys()))
        )
        for color in merged_color_group:
            if color not in group_generation_colors:
                group_generation_colors[color] = []
            if color not in group_golden_colors:
                group_golden_colors[color] = []

        max_set_similarity = 0

        for color in merged_color_group:
            max_set_similarity += calculate_similarity_parallel(
                group_generation_colors[color], group_golden_colors[color]
            )

        self.metrics["precision"] = (
            max_set_similarity / len(generation_colors)
            if len(generation_colors) != 0
            else 0
        )
        if "box" in self.golden_code_file:
            self.metrics["recall"] = (
                max_set_similarity / len(golden_colors)
                if len(golden_colors) != 0
                else 0
            )
        else:
            self.metrics["recall"] = max_set_similarity / len(golden_colors)
        if self.metrics["precision"] + self.metrics["recall"] == 0:
            self.metrics["f1"] = 0
        else:
            self.metrics["f1"] = (
                2
                * self.metrics["precision"]
                * self.metrics["recall"]
                / (self.metrics["precision"] + self.metrics["recall"])
            )

        return


# layout_evaluator.py LayoutEvaluator: __init__ and _calculate_metrics.
class LayoutEvaluator:
    def __init__(self) -> None:
        self.metrics = {"precision": 0, "recall": 0, "f1": 0}

    def _calculate_metrics(
        self, generation_layouts: List[Tuple], golden_layouts: List[Tuple]
    ):
        """
        Calculate the metrics

        Args:
            - generation_layouts: List of tuples of texts, [(x, y, x_rel, y_rel, text), ...]
            - golden_layouts: List of tuples of texts, [(x, y, x_rel, y_rel, text), ...]
        """
        if len(generation_layouts) == 0 or len(golden_layouts) == 0:
            self.metrics["precision"] = 0
            self.metrics["recall"] = 0
            self.metrics["f1"] = 0
            return

        len_generation = len(generation_layouts)
        len_golden = len(golden_layouts)

        n_correct = 0
        for t in golden_layouts:
            if t in generation_layouts:
                n_correct += 1
                generation_layouts.remove(t)

        self.metrics["precision"] = n_correct / len_generation
        self.metrics["recall"] = n_correct / len_golden
        if self.metrics["precision"] + self.metrics["recall"] == 0:
            self.metrics["f1"] = 0
        else:
            self.metrics["f1"] = (
                2
                * self.metrics["precision"]
                * self.metrics["recall"]
                / (self.metrics["precision"] + self.metrics["recall"])
            )

        return


def unpack(report: dict) -> dict:
    """The worker's logs: zlib+base64 JSON, the only codec the sandbox's
    stock Python has inside the 64 KiB sandbox report."""
    return json.loads(zlib.decompress(base64.b64decode(report["logs"])))


def low_level(generated: dict, golden: dict, golden_code_file: str):
    """code4evaluation on one row's logs: (metrics per evaluator, raisers).

    The color logs get the color suffix's `filter_color` (deferred from sandbox)."""
    generated, golden = copy.deepcopy(generated), copy.deepcopy(golden)
    for logs in (generated, golden):
        if len(logs["color"]) > 10:
            logs["color"] = filter_color(logs["color"])
    evaluators = {
        "text": TextEvaluator(use_position=False, use_axs=False),
        "chart_type": ChartTypeEvaluator(),
        "color": ColorEvaluator(),
        "layout": LayoutEvaluator(),
    }
    raised = []
    for key, evaluator in evaluators.items():
        evaluator.golden_code_file = golden_code_file
        try:
            evaluator._calculate_metrics(generated[key], golden[key])
        except Exception:  # VLMEvalKit: the row keeps this evaluator's metrics
            raised.append(key)
    return {key: dict(evaluators[key].metrics) for key in KEYS}, raised


def statuses(report: dict | None) -> dict:
    runs = (report or {}).get("runs", {})
    return {
        key: run["status"] + ("" if run.get("log", "ok") == "ok" else "/" + run["log"])
        for key, run in runs.items()
    }


def reference_logs(case: dict, reference: dict | None) -> dict:
    """The ground truth's logs; anything but a program-level outcome stops."""
    where = f"ChartMimic reference {case['id']}"
    if reference is None or reference.get("oversize"):
        raise RuntimeError(where + " returned no usable report from sandbox")
    for evaluator, run in reference["runs"].items():
        error = run.get("error") or ""
        if run["status"] == "timeout" or "No module named" in error:
            raise RuntimeError(f"{where}: {evaluator} {run['status']}: {error[-300:]}")
    return unpack(reference)


def score(case: dict, completion: str, results: list) -> dict:
    (image, report), (_, reference) = results
    golden = reference_logs(case, reference)
    split = SPLITS[case["split"]]
    row = {
        "id": case["id"],
        "split": case["split"],
        "index": case["index"],
        "reference_image": f"./{split}/{case['id']}.png",  # ARCHIVE member
        "code_found": extract_code(completion) not in (None, ""),
        "executed": bool(report and report.get("executed")),
        "rendered": image is not None,
        "render": ((report or {}).get("render") or {}).get("backend")
        or ((report or {}).get("render") or {}).get("status"),
        "worker_failed": report is None,
        "runs": statuses(report),
        "reference_runs": statuses(reference),
        "raised": [],
    }
    metrics = {key: {"precision": 0, "recall": 0, "f1": 0} for key in KEYS}
    if row["executed"] and report.get("logs") is not None:
        golden_code_file = f"dataset/{split}/{case['id']}.py"
        metrics, row["raised"] = low_level(unpack(report), golden, golden_code_file)
    row["logs_missing"] = row["executed"] and report.get("logs") is None
    row.update({key: metrics[key]["f1"] for key in KEYS})
    row["low_level"] = sum(row[key] for key in KEYS) / len(KEYS)
    row["metrics"] = metrics
    return row


def aggregate(rows: list[dict]) -> dict:
    count = len(rows)
    executed = [row for row in rows if row["executed"]]

    def mean(values, denominator):
        values = list(values)
        return 100 * sum(values) / denominator if denominator else 0.0

    # Primary (official code_pass): unexecuted rows count 0 in every metric.
    values = {key: mean((row[key] for row in rows), count) for key in KEYS}
    only = {key: mean((row[key] for row in executed), len(executed)) for key in KEYS}
    runs = Counter(
        f"{side}:{name}:{status}"
        for row in rows
        for side in ("runs", "reference_runs")
        for name, status in row[side].items()
        if status != "ok"
    )
    return {
        "split": rows[0]["split"] if rows else split_name(),
        "rows": count,
        "executed": len(executed),
        "exec_rate": mean((row["executed"] for row in rows), count),
        **values,
        "low_level": sum(values.values()) / len(KEYS),
        **{key + "_executed_only": value for key, value in only.items()},
        "low_level_executed_only": sum(only.values()) / len(KEYS),
        "high_level": None,  # the judge job: JUDGE_PROMPT on the saved renders
        "code_found": sum(row["code_found"] for row in rows),
        "rendered": sum(row["rendered"] for row in rows),
        "render_status": dict(Counter(str(row["render"]) for row in executed)),
        "worker_failed": sum(row["worker_failed"] for row in rows),
        "logs_missing": sum(row["logs_missing"] for row in rows),
        "raised": dict(Counter(key for row in rows for key in row["raised"])),
        "non_ok_runs": dict(sorted(runs.items())),
    }


def judge_parts(reference_png: bytes, generated_png: bytes) -> list:
    """GPT4EvaluationAgent._constract_conversation: text, reference, response."""
    return [("text", JUDGE_PROMPT), ("image", reference_png), ("image", generated_png)]


def judge_score(resp):
    """VLMEvalKit chartmimic.py extract_gpt_score, verbatim (0 if absent)."""
    # First match: standard or markdown-styled "Score: 91/100", "Score: **91/100**", etc
    pattern = r"^\s*Score:\s*[*_~`]*\**\s*(\d+)\s*/\s*100\s*[*_~`]*\**"
    m = re.search(pattern, resp, re.IGNORECASE | re.MULTILINE)
    if m:
        return int(m.group(1))

    # Fallback match: match "Score: 91", "Score: **91**", "Score: *91*", etc
    fallback_pattern = r"Score:\s*[*_~`]*\**\s*(\d+)\s*[*_~`]*\**"
    matches = list(re.finditer(fallback_pattern, resp, re.IGNORECASE))
    if matches:
        return int(matches[-1].group(1))

    return 0


def blank(image) -> bool:
    """GPT4EvaluationDataset._is_png_white: every pixel above 254 is not judged."""
    return all(low > 254 for low, _ in image.convert("RGB").getextrema())
