"""Design2Code (484 C4 webpages, direct prompting): the official visual score.

NoviScl/Design2Code@7a575e4c on SALT-NLP/Design2Code-hf@9d23e96b (the
raw Design2Code@e2f61f6e HTML files, with its file names as case ids).
prompting/gpt4v.py direct_prompting sends one user turn [prompt, screenshot];
App. D: greedy, at most 4096 new tokens. The reply is stripped and cleaned by
gpt4v_utils.cleanup_response. metrics/visual_score.py visual_eval_v3_multi
pre-processes the prediction (dedup_post_gen.check_repetitive_content,
make_html, truncate_repeated_html_elements), screenshots the prediction and
the reference plus two colour-perturbed copies of each (ocr_free_utils
process_html, offsets 0 and 50) to locate text blocks, matches the blocks
(find_possible_merge, scipy linear_sum_assignment) and scores Block-Match,
Text, Position, Color (CIEDE2000) and CLIP ViT-B/32 on Telea-inpainted,
square-resized screenshots. Only the six screenshots run in sandbox (two
programs, design2code_worker.py); the HTML transforms and the metrics are the
official functions, executed from the user's checkout (below).
check_repetitive_content cuts a prediction where a 100-character
chunk of tag-stripped text (CSS included) resembles four earlier ones; it
empties 5 of 10 references scored as predictions (counted per case).

At the pinned commit visual_score.py:458-467 does not parse (mixed indentation;
re-indented the only consistent way) and its try/except is commented out, so an
error would stop the official run: here it scores 0 on every metric (the
commented-out handler) and is counted. A failed screenshot is the official
blank 1280x960 page, so nothing is skipped and a failed render keeps the CLIP
of a blank page. CLIP runs on CPU in float32 (official: float16 on CUDA when
present). Low-L is the mean of Block, Text, Position and Color and High-L is
CLIP (VisCodex Tables 1 and 5, whose baselines VinciCoder Table 3 copies);
`overall` is the official final score, 0.2 x the five.

The official code is not redistributed: set TRICODER_D2C_EVALUATOR to a
checkout of github.com/NoviScl/Design2Code at 7a575e4c. load() checks the five
files below by SHA-256 and executes, in one namespace, the prompt of
prompting/gpt4v.py direct_prompting, gpt4v_utils.cleanup_response,
dedup_post_gen.map_positions and check_repetitive_content, and every top-level
def/class of metrics/ocr_free_utils.py and metrics/visual_score.py (their
module-level imports and model loading are replaced by load() and models()).
Runtime patches, none changing a score: visual_score.py:458-467 is re-indented;
os.system is a no-op in that namespace (sandbox already took the screenshots
and the files live in a temporary directory); SequenceMatcher(...).ratio() is
memoized per case (find_possible_merge recomputes every pair per candidate
merge: O(n^3) ratios, hours for ~250-block pages).
"""

from __future__ import annotations

import ast
import base64
import difflib
import functools
import hashlib
import json
import locale
import os
import re
import tempfile
import zlib
import types
from collections import Counter
from copy import deepcopy
from pathlib import Path

NAME = "design2code"
WORKER = Path(__file__).with_name("design2code_worker.py")
SAMPLING = {"max_tokens": 4096, "temperature": 0.0}
SCORE_IN_PROCESSES = True  # pure-Python pixel scans and block matching
PARQUET = "Design2Code-hf/data/train-00000-of-00001.parquet"
RICK = "Design2Code-hf/rick.jpg"
INVENTORY = "Design2Code/_verified_inventory.json"  # sha256 -> official file name
# clip.load("ViT-B/32") file: openaipublic.azureedge.net/clip/models/<sha256>/.
CLIP = "models/openai-clip-vit-b-32/ViT-B-32.pt"
KEYS = ("block", "text", "position", "color", "clip")
# sandbox has no network; the official screenshots fetched these (counted, not scored).
EXTERNAL = re.compile(
    r"<(?:link|script|img|iframe|source|video|audio|embed)\b[^>]*\b(?:href|src)\s*=\s*"
    r"""["']?(?:https?:)?//|url\(\s*["']?(?:https?:)?//|@import\s+["'](?:https?:)?//""",
    re.I,
)
EVALUATOR = "TRICODER_D2C_EVALUATOR"
EVALUATOR_REV = "7a575e4c33f417c4be5c64072b8f5798de0d0f99"
SOURCES = {  # path in the checkout: (sha256, definitions taken; None = all)
    "Design2Code/prompting/gpt4v.py": (
        "45baeca30ce1ee3024c76aa994c77ea80d1c0fc85ab4721f9229609d837bab32",
        (),
    ),
    "Design2Code/prompting/gpt4v_utils.py": (
        "990271db57d4037ba040d5dc9eff909b34d38ee432a7485a7646d277a49421b5",
        ("cleanup_response",),
    ),
    "Design2Code/data_utils/dedup_post_gen.py": (
        "9b9d6b8eb150dba575d6d322a9d997f24f4cbaef8d4a362379139b9bf56dc4e1",
        ("map_positions", "check_repetitive_content"),
    ),
    "Design2Code/metrics/ocr_free_utils.py": (
        "8ac528d2ca702d316a4c4594dd5f58a78b9f9e76a1ca5daaf320f15355c4446f",
        None,
    ),
    "Design2Code/metrics/visual_score.py": (
        "be04fc266b8a992f224afd11771d1f9b7ff9a30eefb3a9f65e8c6762115d1f54",
        None,
    ),
}
UP: dict = {}  # the official definitions and the globals they read


def cases(root: Path) -> list[dict]:
    import pyarrow.parquet as pq

    names = {
        entry["sha256"]: entry["path"]
        for entry in json.loads((root / INVENTORY).read_bytes())["payload_files"]
    }
    rick = (root / RICK).read_bytes()
    return [
        {
            "id": names[hashlib.sha256(row["text"].encode()).hexdigest()][:-5],
            "html": row["text"],
            "image": row["image"]["bytes"],
            "rick": rick,
            "clip": str(root / CLIP),
        }
        for row in pq.read_table(root / PARQUET).to_pylist()
    ]


def prompt(case: dict) -> dict:
    load()
    return {"parts": [("text", UP["PROMPT"]), ("image", case["image"])]}


def html_of(completion: str) -> str:
    """gpt4v.py:39-40: the reply is stripped, then cleaned."""
    return UP["cleanup_response"](completion.strip())


def pages(html: str, predicted: bool) -> list[str]:
    """The three files get_blocks_ocr_free screenshots: the page (pre-processed
    first when predicted, visual_score.py:442) and its two process_html copies."""
    with tempfile.TemporaryDirectory() as temporary:
        page = os.path.join(temporary, "page.html")
        with open(page, "w") as file:
            file.write(html)
        if predicted:
            UP["pre_process"](page)
        names = UP["get_itermediate_names"](page.replace(".html", ".png"))[:3]
        UP["process_html"](names[0], names[1])
        UP["process_html"](names[0], names[2], offset=50)
        return [Path(name).read_bytes().decode() for name in names]


def request(html: str, predicted: bool, rick: bytes) -> str:
    # Raw zlib: the decoder is the sandbox VM's stdlib; three copies of a large
    # reference page exceed the 1 MiB sandbox request uncompressed.
    packed = zlib.compress(json.dumps(pages(html, predicted)).encode(), 9)
    return json.dumps(
        {
            "pages": base64.b64encode(packed).decode(),
            "rick": base64.b64encode(rick).decode(),
        }
    )


def programs(case: dict, completion: str) -> list[tuple[str, str]]:
    """Prediction then reference; an unprocessable prediction (e.g. nesting
    too deep for bs4) skips sandbox ("none" never runs) and score() zeroes it."""
    load()
    try:
        generated = ("html", request(html_of(completion), True, case["rick"]))
    except Exception:
        generated = ("none", "")
    return [generated, ("html", request(case["html"], False, case["rick"]))]


def checkout() -> Path:
    root = os.environ.get(EVALUATOR, "")
    missing = [name for name in SOURCES if not (Path(root) / name).is_file()]
    if not root or missing:
        raise FileNotFoundError(
            f"{EVALUATOR} must point to a checkout of "
            f"https://github.com/NoviScl/Design2Code at {EVALUATOR_REV} "
            f"(missing {missing[0] if root else 'the variable'})"
        )
    return Path(root)


def official(path: Path, text: str, names) -> list:
    """The top-level defs/classes `names` (None: all) of one official file."""
    if path.name == "visual_score.py":  # :458-467 mix indentations and do not parse
        lines = text.split("\n")
        for index in range(457, 467):
            body = lines[index].lstrip()
            indent = 8 if body.startswith(("if ", "elif ")) else 12
            lines[index] = " " * indent + body
        text = "\n".join(lines)
    return [
        node
        for node in ast.parse(text, str(path)).body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and (names is None or node.name in names)
    ]


def direct_prompt(path: Path, text: str) -> str:
    """gpt4v.py direct_prompting's prompt: its `direct_prompt += "..."` lines."""
    function = next(
        node
        for node in ast.parse(text, str(path)).body
        if isinstance(node, ast.FunctionDef) and node.name == "direct_prompting"
    )
    return "".join(
        node.value.value
        for node in function.body
        if isinstance(node, ast.AugAssign) and node.target.id == "direct_prompt"
    )


@functools.cache
def ratio(isjunk, a, b) -> float:
    return difflib.SequenceMatcher(isjunk, a, b).ratio()


class SequenceMatcher:
    """The official code only calls SequenceMatcher(None, a, b).ratio()."""

    def __init__(self, isjunk, a, b):
        self.args = isjunk, a, b

    def ratio(self) -> float:
        return ratio(*self.args)


def load() -> None:
    """Executes the official definitions once per process tree, with
    visual_score.py:1-29 and ocr_free_utils.py:1-6 imports bound lazily: the
    runner and the tests import this module without them."""
    global UP
    if UP:
        return
    import cv2
    import numpy as np
    import torch
    from bs4 import BeautifulSoup, Comment, NavigableString, Tag
    from colormath.color_conversions import convert_color
    from colormath.color_diff import delta_e_cie2000
    from colormath.color_objects import LabColor, sRGBColor
    from PIL import Image, ImageColor
    from scipy.optimize import linear_sum_assignment

    root = checkout()
    quiet_os = types.ModuleType("os")
    vars(quiet_os).update(vars(os))
    quiet_os.system = lambda command: 0
    namespace = dict(
        np=np, cv2=cv2, torch=torch, Image=Image, ImageColor=ImageColor,
        BeautifulSoup=BeautifulSoup, Comment=Comment, NavigableString=NavigableString,
        Tag=Tag, convert_color=convert_color, delta_e_cie2000=delta_e_cie2000,
        LabColor=LabColor, sRGBColor=sRGBColor,
        linear_sum_assignment=linear_sum_assignment, os=quiet_os, re=re,
        difflib=difflib, Path=Path, deepcopy=deepcopy, Counter=Counter,
        SequenceMatcher=SequenceMatcher, model=None, preprocess=None, device=None,
    )  # fmt: skip
    for name, (digest, names) in SOURCES.items():
        path = root / name
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"{path} differs from Design2Code@{EVALUATOR_REV}")
        text = data.decode("utf-8")
        if name.endswith("gpt4v.py"):
            namespace["PROMPT"] = direct_prompt(path, text)
            continue
        namespace["__file__"] = str(path)  # get_blocks_ocr_free formats it
        module = ast.Module(official(path, text, names), type_ignores=[])
        exec(compile(module, str(path), "exec"), namespace)
    # visual_score.py:5-7: colormath still calls numpy.asscalar
    setattr(np, "asscalar", namespace["patch_asscalar"])  # noqa: B010
    if os.environ.get("VINCICODER_D2C_REPETITION_FILTER") == "0":
        # Sensitivity only: pre_process without its check_repetitive_content cut.
        namespace["check_repetitive_content"] = lambda *args, **kwargs: None
    UP = namespace  # the globals of the official functions: models() sets CLIP here


def models(path: str) -> None:
    """CLIP as visual_score.py:32-33 loads it, from the staged file, on CPU.
    Loaded once before the scorer pool forks, so workers share it."""
    UP["torch"].set_num_threads(1)
    if UP["model"] is None:
        import clip

        UP["device"] = "cpu"
        UP["model"], UP["preprocess"] = clip.load(path, device="cpu")


def prepare(root: Path) -> None:
    """Fail before generation unless the scorer, its files and CLIP load."""
    load()
    for path in (root / PARQUET, root / RICK, root / INVENTORY, root / CLIP):
        if not path.is_file():
            raise FileNotFoundError(f"Design2Code file missing: {path}")
    # The official code reads and writes HTML with the platform encoding.
    if locale.getpreferredencoding(False).lower().replace("-", "") != "utf8":
        raise RuntimeError("Design2Code scoring needs a UTF-8 locale")
    models(str(root / CLIP))


def screenshots(image, report) -> list:
    """The worker's stacked [page, _p, _p_1] screenshots; a failed program is
    three official blank pages (screenshot_single.py:31-33)."""
    if image is None:
        return [UP["Image"].new("RGB", (1280, 960), color="white")] * 3
    if (max(w for w, _ in report["sizes"]), sum(h for _, h in report["sizes"])) != (
        image.size
    ):
        raise ValueError("Design2Code screenshot stack differs from its report")
    shots, top = [], 0
    for width, height in report["sizes"]:
        shots.append(image.crop((0, top, width, top + height)))
        top += height
    return shots


def score(case: dict, completion: str, results: list) -> dict:
    load()
    models(case["clip"])  # a load error stops the run, never a 0 score
    ratio.cache_clear()
    shots = [screenshots(image, report) for image, report in results]
    row = {
        "id": case["id"],
        "rendered": results[0][0] is not None,
        "external_resources": bool(EXTERNAL.search(completion)),
        "screenshot_errors": [
            3 if image is None else sum(map(bool, report["errors"]))
            for image, report in results
        ],
    }
    try:
        with tempfile.TemporaryDirectory() as temporary:
            files = []
            for stem, html, side in zip(
                ("pred", "ref"), (html_of(completion), case["html"]), shots
            ):
                files.append(os.path.join(temporary, stem + ".html"))
                with open(files[-1], "w") as file:
                    file.write(html)
                png = files[-1][:-5] + ".png"
                intermediate = UP["get_itermediate_names"](png)[3:]
                for name, shot in zip((png, *intermediate), side):
                    shot.save(name)
            _, final, values = UP["visual_eval_v3_multi"]([files[:1], files[1]])[0]
            # check_repetitive_content renames a prediction it cuts to *_old.txt.
            row["repetition_truncated"] = os.path.exists(files[0][:-5] + "_old.txt")
    except Exception as error:  # visual_score.py:568-570, commented out upstream
        final, values = 0.0, (0.0,) * 5
        row["error"] = f"{type(error).__name__}: {error}"[:300]
    row["overall"] = float(final)
    row.update(zip(KEYS, map(float, values)))
    return row


def aggregate(rows: list[dict]) -> dict:
    """multi_processing_eval.py:117-123: plain means over every case, x100."""
    count = len(rows)
    means = {
        key: 100 * sum(row[key] for row in rows) / count if count else 0.0
        for key in (*KEYS, "overall")
    }
    return {
        "rows": count,
        "render_failures": sum(not row["rendered"] for row in rows),
        "external_resources": sum(row["external_resources"] for row in rows),
        "reference_screenshot_errors": sum(row["screenshot_errors"][1] for row in rows),
        "score_errors": sum("error" in row for row in rows),
        "repetition_truncated": sum(
            row.get("repetition_truncated", False) for row in rows
        ),
        **means,
        "low_level": sum(means[key] for key in KEYS[:4]) / 4,
        "high_level": means["clip"],
    }
