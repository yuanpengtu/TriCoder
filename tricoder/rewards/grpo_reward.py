"""EasyR1 batch reward backed by the local DINO scorer and isolated renderer.

Importing this entrypoint does not import Torch, load weights, or render code.
Paths and the Ray worker's logical CUDA device must be supplied explicitly.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_RUNTIME: tuple | None = None
_THREE_D: tuple | None = None
LANGUAGES = ("python", "svg", "html", "latex")
# R and FigCodeBench-worded LaTeX and Python programs (ours, not upstream) render
# exactly as FigCodeBench evaluates them: its sandbox worker and per-language archive,
# timeout and batch (tricoder.eval.figcodebench SANDBOX_RUNTIMES/SANDBOX_TIMEOUTS/
# SANDBOX_BATCH). R: png(8 x 6 in, 300 dpi); LaTeX: XeLaTeX, page 1 at 300 dpi;
# Python: show/savefig removed, savefig at 300 dpi appended, so a figsize copied
# in pixels from the prompt fails as it does in FigCodeBench.
FCB_WORKER = Path(__file__).resolve().parents[1] / "eval" / "figcodebench_worker.py"
FCB_ROUTES = {  # reward language: (worker mode, archive, sha256, timeout, batch)
    "r": (
        "R",
        "store://tricoder/"
        "sandbox_runtime_x86_figcodebench_r_20261015T0315/runtime.tar.gz",
        "13445d6c3df3c5f709cea866029f165ebf56bff332fd969a4befb2dd66574903",
        60,
        4,
    ),
    "fcb_latex": (
        "latex",
        "store://tricoder/"
        "sandbox_runtime_x86_figcodebench_latex_20261013T2205/runtime.tar.gz",
        "5f0066e1acf2fb1d755af7c90a94f8ac2f9f0973285bdda2078d682c60382119",
        150,
        4,
    ),
    "fcb_python": (
        "python",
        "store://tricoder/"
        "sandbox_runtime_x86_figcodebench_python_20261013T1825/runtime.tar.gz",
        "349b63b95db08650771f12546aa8913c23c15f2b112f0a0e0d6fa40ad200e2b0",
        60,
        4,  # programs per request (2..16); each still runs alone in its unit
    ),
}
FCB_PROBES = {
    "r": "plot(1:10)",
    "fcb_latex": "\\documentclass[tikz]{standalone}\\begin{document}"
    "\\tikz\\draw (0,0) -- (1,1);\\end{document}",
    "fcb_python": "import matplotlib.pyplot as plt\nplt.plot([1, 2])",
}
# 3D records (ours): ground_truth {"reward": "3d", "references": <directory of the
# four official reference views, relative to the RL image directory>}; scored by
# tricoder.rewards.reward_3d with the pinned sandbox Blender runtime.
THREE_D = '{"reward": "3d"'
# VINCICODER_SVG_SSIM=1 moves
# 0.1 of the SVG rows' 0.9 visual weight from DINOv2 to SSIM (reward.ssim). Within
# a UniSVG problem SSIM varies ~2.4x as much as DINOv2, so 0.1 keeps it at about
# a third of DINOv2's share of the group signal.
SVG_SSIM_WEIGHT = 0.1
# With
# VINCICODER_STRUCTURE_REFERENCES set, ChemDraw and ChartMimic rows whose
# reference is in that table take 0.3 of their visual score from a structure term.
STRUCTURE_WEIGHT = 0.3
# The program runs in the capturing process and owns /job: one that names the
# capture's report, internals or a hard exit scores 0 on the term.
STRUCTURE_TAMPER = re.compile(
    r"result\.json|program\.txt|_exit|sys\.modules|_getframe|f_back|gc\.get_objects"
    r"|capture_(?:figures|molecules)|molecule_scores|TRICODER"
)
REFERENCE_HEADER = "#TRICODER_REFERENCE "
_STRUCTURE: tuple | None = None


def render_concurrency() -> int:
    """Concurrent sandbox renders per reward call; an execution setting only."""
    value = os.environ.get("VINCICODER_RENDER_CONCURRENCY", "1")
    if not value.isdecimal() or not 1 <= int(value) <= 256:
        raise ValueError("VINCICODER_RENDER_CONCURRENCY must be an integer in 1..256")
    return int(value)


def _path(value: str | Path | None, variable: str, *, directory: bool) -> Path:
    raw = value if value is not None else os.environ.get(variable)
    if not raw or not Path(raw).is_absolute():
        raise ValueError(f"{variable} must be an explicit absolute local path")
    path = Path(raw).resolve(strict=True)
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"{variable} has the wrong path type")
    return path


def reward_settings(
    *,
    model_path=None,
    reward_device=None,
    image_dir=None,
    render_runtime=None,
    render_worker=None,
    browser_root=None,
    tex_root=None,
    render_timeout=30,
    batch_size=16,
    max_tiles_per_batch=4,
    render_backend=None,
    sandbox_cli=None,
    sandbox_runtime_uri=None,
    sandbox_runtime_sha256=None,
    sandbox_python_runtime_uri=None,
    sandbox_python_runtime_sha256=None,
    sandbox_browser_runtime_uri=None,
    sandbox_browser_runtime_sha256=None,
    sandbox_pyplot_runtime_uri=None,
    sandbox_pyplot_runtime_sha256=None,
    render_batch=None,
    reward_devices=None,
    figcodebench_programs=None,
    threedcb_root=None,
    structure_references=None,
) -> dict:
    device = reward_device or os.environ.get("VINCICODER_REWARD_DEVICE")
    if not isinstance(device, str) or not re.fullmatch(r"cuda:\d+", device):
        raise ValueError(
            "reward_device must explicitly name a Ray-local CUDA device, e.g. cuda:0"
        )
    # Scorer GPUs inside the reward worker, an execution setting: each pair is
    # scored unchanged on one of them (upstream ran 4-GPU DataParallel).
    devices = tuple(
        (reward_devices or os.environ.get("VINCICODER_REWARD_DEVICES") or device).split(
            ","
        )
    )
    if (
        devices[0] != device
        or len(set(devices)) != len(devices)
        or len(devices) > 8
        or not all(re.fullmatch(r"cuda:\d+", name) for name in devices)
    ):
        raise ValueError(
            "reward_devices must be distinct CUDA devices led by reward_device"
        )
    for value, name, maximum in (
        (batch_size, "batch_size", 32),
        (max_tiles_per_batch, "max_tiles_per_batch", 16),
    ):
        if type(value) is not int or not 1 <= value <= maximum:
            raise ValueError(f"{name} must be 1..{maximum}")
    if type(render_timeout) not in (int, float) or not 1 <= render_timeout <= 60:
        raise ValueError("render_timeout must be 1..60 seconds")
    backend = render_backend or os.environ.get("VINCICODER_RENDER_BACKEND", "local")
    if backend not in {"local", "sandbox"}:
        raise ValueError("render_backend must explicitly be local or sandbox")
    settings = {
        "model_path": _path(model_path, "VINCICODER_DINO_MODEL_PATH", directory=True),
        "reward_device": device,
        "reward_devices": devices,
        "image_dir": _path(image_dir, "VINCICODER_RL_IMAGE_DIR", directory=True),
        "render_worker": _path(
            render_worker, "VINCICODER_RENDER_WORKER", directory=False
        ),
        "render_timeout": render_timeout,
        "batch_size": batch_size,
        "max_tiles_per_batch": max_tiles_per_batch,
    }
    settings["render_backend"] = backend
    settings["figcodebench_programs"] = (
        figcodebench_programs
        if figcodebench_programs is not None
        else os.environ.get("VINCICODER_REWARD_FIGCODEBENCH", "0") == "1"
    )
    if settings["figcodebench_programs"] not in (True, False) or (
        settings["figcodebench_programs"] and backend != "sandbox"
    ):
        raise ValueError("FigCodeBench programs are rewarded only through sandbox")
    # The official 3DCodeBench tree: its answer stripping and render scripts.
    settings["threedcb_root"] = (
        _path(threedcb_root, "VINCICODER_3DCB_ROOT", directory=True)
        if threedcb_root is not None or os.environ.get("VINCICODER_3DCB_ROOT")
        else None
    )
    if settings["threedcb_root"] is not None and backend != "sandbox":
        raise ValueError("3D records are rewarded only through the sandbox backend")
    settings["structure_references"] = (
        _path(
            structure_references,
            "VINCICODER_STRUCTURE_REFERENCES",
            directory=False,
        )
        if structure_references is not None
        or os.environ.get("VINCICODER_STRUCTURE_REFERENCES")
        else None
    )
    if settings["structure_references"] is not None and backend != "sandbox":
        raise ValueError("structure terms are rewarded only through the sandbox backend")
    if backend == "local":
        settings.update(
            render_runtime=_path(
                render_runtime, "VINCICODER_RENDER_RUNTIME", directory=True
            ),
            browser_root=_path(browser_root, "VINCICODER_BROWSER_ROOT", directory=True),
            tex_root=_path(tex_root, "VINCICODER_TEX_ROOT", directory=True),
        )
    else:
        if type(render_timeout) is not int:
            raise ValueError("sandbox render timeout must be an integer")
        settings.update(
            sandbox_cli=_path(sandbox_cli, "VINCICODER_SANDBOX_CLI", directory=False),
            sandbox_runtime_uri=sandbox_runtime_uri
            or os.environ.get("VINCICODER_SANDBOX_RUNTIME_URI"),
            sandbox_runtime_sha256=sandbox_runtime_sha256
            or os.environ.get("VINCICODER_SANDBOX_RUNTIME_SHA256"),
            sandbox_python_runtime_uri=sandbox_python_runtime_uri
            or os.environ.get("VINCICODER_SANDBOX_PYTHON_RUNTIME_URI"),
            sandbox_python_runtime_sha256=sandbox_python_runtime_sha256
            or os.environ.get("VINCICODER_SANDBOX_PYTHON_RUNTIME_SHA256"),
            # Optional smallest-archive routing (pixel-identical, faster).
            sandbox_browser_runtime_uri=sandbox_browser_runtime_uri
            or os.environ.get("VINCICODER_SANDBOX_BROWSER_RUNTIME_URI"),
            sandbox_browser_runtime_sha256=sandbox_browser_runtime_sha256
            or os.environ.get("VINCICODER_SANDBOX_BROWSER_RUNTIME_SHA256"),
            sandbox_pyplot_runtime_uri=sandbox_pyplot_runtime_uri
            or os.environ.get("VINCICODER_SANDBOX_PYPLOT_RUNTIME_URI"),
            sandbox_pyplot_runtime_sha256=sandbox_pyplot_runtime_sha256
            or os.environ.get("VINCICODER_SANDBOX_PYPLOT_RUNTIME_SHA256"),
            # Programs per sandbox request on archive-heavy routes (1: unbatched).
            render_batch=render_batch
            or int(os.environ.get("VINCICODER_RENDER_BATCH", "1")),
        )
        if not all(
            settings[name]
            for name in (
                "sandbox_runtime_uri",
                "sandbox_runtime_sha256",
                "sandbox_python_runtime_uri",
                "sandbox_python_runtime_sha256",
            )
        ):
            # Charts need squarify and ChemDraw RDKit/Indigo; LaTeX keeps the TeX one.
            raise ValueError(
                "sandbox reward requires the pinned all-language and Python runtimes"
            )
    return settings


def preflight_renderer(settings: dict):
    from tricoder.sandbox.errors import RenderInfrastructureError
    from tricoder.sandbox.local import SandboxRenderer

    if settings.get("render_backend", "local") == "sandbox":
        from tricoder.sandbox.service import BatchingRenderer, ServiceRenderer

        renderer = ServiceRenderer(
            cli=settings["sandbox_cli"],
            worker=settings["render_worker"],
            runtime_uri=settings["sandbox_runtime_uri"],
            runtime_sha256=settings["sandbox_runtime_sha256"],
            python_runtime_uri=settings["sandbox_python_runtime_uri"],
            python_runtime_sha256=settings["sandbox_python_runtime_sha256"],
            browser_runtime_uri=settings.get("sandbox_browser_runtime_uri"),
            browser_runtime_sha256=settings.get("sandbox_browser_runtime_sha256"),
            pyplot_runtime_uri=settings.get("sandbox_pyplot_runtime_uri"),
            pyplot_runtime_sha256=settings.get("sandbox_pyplot_runtime_sha256"),
            timeout=settings["render_timeout"],
        )
        if settings.get("render_batch", 1) > 1:
            renderer = BatchingRenderer(renderer, size=settings["render_batch"])
    else:
        renderer = SandboxRenderer(
            runtime=settings["render_runtime"],
            worker=settings["render_worker"],
            browser_root=settings["browser_root"],
            tex_root=settings["tex_root"],
            timeout=settings["render_timeout"],
        )
    report = renderer.preflight(languages=LANGUAGES)
    if set(report) != set(LANGUAGES):
        raise RenderInfrastructureError(
            "all four renderer infrastructure probes are required"
        )
    if settings.get("figcodebench_programs"):
        from tricoder.sandbox.service import BatchingRenderer, ServiceRenderer

        routes = {
            language: (
                mode,
                BatchingRenderer(
                    ServiceRenderer(
                        cli=settings["sandbox_cli"],
                        worker=FCB_WORKER,
                        runtime_uri=uri,
                        runtime_sha256=checksum,
                        timeout=timeout,
                    ),
                    size=batch,
                    routes=(None,),
                ),
            )
            for language, (mode, uri, checksum, timeout, batch) in FCB_ROUTES.items()
        }
        renderer = FigCodeBenchRouted(renderer, routes)
        for language, probe in FCB_PROBES.items():
            if renderer(language, probe) is None:
                raise RenderInfrastructureError(f"the {language} probe drew no image")
            report = {**report, language: "ok"}
    return renderer, report


class FigCodeBenchRouted:
    """FigCodeBench languages go to its worker in their archive; others unchanged."""

    def __init__(self, renderer, routes):
        self.renderer, self.routes = renderer, routes

    def __call__(self, language, code):
        if language not in self.routes:
            return self.renderer(language, code)
        mode, renderer = self.routes[language]
        # The worker reads the mode from the request; the sandbox route is a label.
        return renderer.run("latex", json.dumps({"mode": mode, "code": code}))[0]


READ = '    code = Path("program.txt").read_text()\n'
RUN = '        runpy.run_path("program.py", run_name="__main__")\n'


def capture_worker(path: Path, task: str, render_worker: Path) -> Path:
    """structure_terms.py, then the render worker with the task's capture around
    its program run (as tricoder/data/pool2d.py's, which the SNR test used),
    writing result.json {"captured": ...}. ChemDraw also scores there, against
    the reference the request carries in a first line the worker removes (and
    deletes program.txt) before the program runs."""
    import tricoder.rewards.structure_terms as terms

    worker = render_worker.read_text()
    if worker.count(READ) != 1 or worker.count(RUN) != 1:
        raise ValueError("the render worker's program read or run moved")
    read = READ + (
        "    import json\n\n"
        "    reference = None\n"
        f"    if code.startswith({REFERENCE_HEADER!r}):\n"
        '        header, _, code = code.partition("\\n")\n'
        f"        reference = json.loads(header[{len(REFERENCE_HEADER)}:])\n"
        '    Path("program.txt").unlink()\n'
    )
    score = (
        "                if reference is not None:\n"
        "                    scores = molecule_scores(\n"
        '                        [".".join(captured)] if captured else [], reference\n'
        "                    )\n"
        '                    report["term"] = None if scores is None else (\n'
        '                        0.5 * scores["exact"] + 0.5 * scores["mcs_ratio"]\n'
        "                    )\n"
    )
    capture = (
        f"        with capture_{'molecules' if task == 'chemdraw' else 'figures'}()"
        " as captured:\n"
        "            try:\n"
        "        " + RUN + "            finally:\n"
        '                report = {"captured": captured}\n'
        + (score if task == "chemdraw" else "")
        + '                Path("result.json").write_text(json.dumps(report))\n'
    )
    path.write_text(
        Path(terms.__file__).read_text()
        + "\n"
        + worker.replace(READ, read).replace(RUN, capture)
    )
    return path


def first_figure(value):
    """The first figure_data dict inside nested capture lists (snr_p01.py)."""
    while isinstance(value, list) and value:
        value = value[0]
    return value if isinstance(value, dict) else None


class StructureTerms:
    """The structure terms (the SNR-tested definitions): ChemDraw's 0.5
    exact + 0.5 MCS share of the drawn molecules, scored in sandbox (the trainer has
    no RDKit), and the word Dice of the first saved ChartMimic figure's text
    against the reference program's. Rows are found by sha256(ground_truth) in
    the data pipeline's table; others render as before."""

    def __init__(self, settings: dict, renderer):
        import gzip
        import tempfile

        from tricoder.rewards import structure_terms
        from tricoder.sandbox.service import ServiceRenderer

        self.chart_scores = structure_terms.chart_scores
        self.renderer = renderer
        self.table = {}
        with gzip.open(settings["structure_references"], "rt") as rows:
            for line in rows:
                row = json.loads(line)
                if row["task"] not in ("chart", "chemdraw"):
                    raise ValueError("structure reference task must be chart/chemdraw")
                self.table[row["answer_sha256"]] = (row["task"], row["reference"])
        work = Path(tempfile.mkdtemp(prefix="tricoder-structure-"))
        self.capture = {
            task: ServiceRenderer(
                cli=settings["sandbox_cli"],
                worker=capture_worker(
                    work / f"{task}.py", task, settings["render_worker"]
                ),
                runtime_uri=settings["sandbox_runtime_uri"],
                runtime_sha256=settings["sandbox_runtime_sha256"],
                python_runtime_uri=settings["sandbox_python_runtime_uri"],
                python_runtime_sha256=settings["sandbox_python_runtime_sha256"],
                browser_runtime_uri=settings.get("sandbox_browser_runtime_uri"),
                browser_runtime_sha256=settings.get("sandbox_browser_runtime_sha256"),
                pyplot_runtime_uri=settings.get("sandbox_pyplot_runtime_uri"),
                pyplot_runtime_sha256=settings.get("sandbox_pyplot_runtime_sha256"),
                timeout=settings["render_timeout"],
            )
            for task in ("chart", "chemdraw")
        }

    def __call__(self, record, language, code):
        entry = self.table.get(
            hashlib.sha256(str(record.get("ground_truth")).encode()).hexdigest()
        )
        if entry is None or language != "python":
            return None
        task, reference = entry
        if STRUCTURE_TAMPER.search(code):
            return self.renderer(language, code), 0.0
        if task == "chemdraw":
            header = REFERENCE_HEADER + json.dumps(reference) + "\n"
            image, report = self.capture[task].run(language, header + code)
            return image, (report or {}).get("term")
        image, report = self.capture[task].run(language, code)
        captured = (report or {}).get("captured")
        scores = (
            None
            if captured is None
            else self.chart_scores(first_figure(captured), first_figure(reference))
        )
        return image, None if scores is None else scores["text"]


def _structure(settings: dict, renderer):
    """This worker's StructureTerms, or None without a reference table."""
    global _STRUCTURE
    if settings["structure_references"] is None:
        return None
    with _LOCK:
        if _STRUCTURE is None or _STRUCTURE[0] != os.getpid():
            _STRUCTURE = (os.getpid(), StructureTerms(settings, renderer))
        return _STRUCTURE[1]


def _runtime(settings: dict):
    global _RUNTIME
    key = (os.getpid(), tuple(settings.items()))
    with _LOCK:
        if _RUNTIME is not None and _RUNTIME[0][0] == os.getpid():
            if _RUNTIME[0] != key:
                raise ValueError(
                    "reward configuration cannot change inside an initialized worker"
                )
            return _RUNTIME[1:]
        # Infrastructure failures propagate before any model response is scored.
        renderer, _ = preflight_renderer(settings)
        from tricoder.rewards.reward import DinoV2Scorer

        scorers = [
            DinoV2Scorer(
                model_path=settings["model_path"],
                device=device,
                max_tiles_per_batch=settings["max_tiles_per_batch"],
            )
            for device in settings["reward_devices"]
        ]
        scorer = scorers[0]
        if len(scorers) > 1:
            # Load serially: transformers' lazy imports race across threads
            # ("cannot import name 'AutoConfig'", seen on the 4-GPU bench).
            for item in scorers:
                item._get_backbone()
            scorer = ShardedScorer(scorers)
        _RUNTIME = (key, scorer, renderer)
        return scorer, renderer


class ShardedScorer:
    """One scorer per GPU: pairs are dealt round-robin and scored concurrently,
    in input order and bitwise equal to one device (same model, same code)."""

    def __init__(self, scorers):
        self.scorers = scorers
        self.pool = ThreadPoolExecutor(len(scorers))

    def __call__(self, originals, generated):
        if len(originals) != len(generated):
            raise ValueError("Original and generated image batch lengths must match")
        count = len(self.scorers)
        shards = self.pool.map(
            lambda index: self.scorers[index](
                originals[index::count], generated[index::count]
            ),
            range(count),
        )
        scores = [None] * len(originals)
        for index, values in enumerate(shards):
            values = list(values)
            if len(values) != len(scores[index::count]):
                raise ValueError("Scorer returned a mismatched number of visual scores")
            scores[index::count] = values
        return scores


def _input_image(value: Any, root: Path):
    from PIL import Image
    from tricoder.rewards.reward import MAX_PIXELS

    if isinstance(value, Image.Image):
        image, owned = value, False
    elif isinstance(value, (str, Path)):
        path = Path(value)
        path = (
            (root / path).resolve(strict=True)
            if not path.is_absolute()
            else path.resolve(strict=True)
        )
        if not path.is_relative_to(root):
            raise ValueError("reward image must remain within data.image_dir")
        with Image.open(path) as source:
            if source.width * source.height > MAX_PIXELS:
                raise ValueError("reward image exceeds the scorer pixel limit")
            source.load()
            image = source.convert("RGB")
        owned = True
    else:
        raise ValueError("EasyR1 image must be a local path or PIL image")
    if image.width < 1 or image.height < 1 or image.width * image.height > MAX_PIXELS:
        if owned:
            image.close()
        raise ValueError("invalid reward image dimensions")
    return image, owned


def compute_score(
    reward_inputs: list[dict[str, Any]], format_weight: float = 0.1, **kwargs
) -> list[dict[str, float]]:
    """Accept the exact EasyR1 list contract, preserving order and numeric metrics.

    Bad generated programs retain upstream format credit. Missing input assets,
    sandbox infrastructure failures, and scorer failures stop the worker.
    Only a bounded chunk of original images is decoded at a time.
    """
    if not isinstance(reward_inputs, list):
        raise ValueError("EasyR1 reward input must be a list")
    if type(format_weight) not in (int, float) or format_weight != 0.1:
        raise ValueError("the ViRL recipe requires 0.9 visual + 0.1 format")
    settings = reward_settings(**kwargs)
    if not reward_inputs:
        return []
    scorer, renderer = _runtime(settings)
    structure = _structure(settings, renderer)
    from tricoder.rewards.reward import compute_score as score_batch

    three_d = {
        index: record
        for index, record in enumerate(reward_inputs)
        if isinstance(record, dict)
        and isinstance(record.get("ground_truth"), str)
        and record["ground_truth"].startswith(THREE_D)
    }
    lock = threading.Lock()

    def locked(originals, generated):  # renders overlap; scoring takes turns
        with lock:
            return scorer(originals, generated)

    background = ThreadPoolExecutor(1)
    pending = (
        background.submit(_score_three_d, three_d, settings, locked)
        if three_d
        else None
    )
    two_d = [
        record for index, record in enumerate(reward_inputs) if index not in three_d
    ]

    concurrency = render_concurrency()
    # Two chunks in flight share one render pool, so a chunk's slowest render
    # (a LaTeX timeout of up to 150 s) no longer idles the pool before the next
    # chunk starts. Decoded originals stay within the old
    # bound of one chunk of 4 x concurrency.
    chunk = max(settings["batch_size"], 2 * concurrency)

    def score_chunk(records, pool):
        inputs, owned_images = [], []
        try:
            for record in records:
                if not isinstance(record, dict) or not all(
                    isinstance(record.get(key), str)
                    for key in ("problem", "response", "ground_truth")
                ):
                    raise ValueError(
                        "EasyR1 inputs require string problem, response, and ground_truth"
                    )
                multimodal = record.get("multi_modal_data")
                images = (
                    multimodal.get("images") if isinstance(multimodal, dict) else None
                )
                if not isinstance(images, (list, tuple)) or len(images) != 1:
                    raise ValueError(
                        "converted ViRL records must contain exactly one original image"
                    )
                image, owned = _input_image(images[0], settings["image_dir"])
                if owned:
                    owned_images.append(image)
                inputs.append(
                    {**record, "multi_modal_data": {**multimodal, "images": [image]}}
                )
            return score_batch(
                inputs,
                format_weight=0.1,
                scorer=locked,
                render=renderer,
                batch_size=settings["batch_size"],
                render_concurrency=concurrency,
                ssim_weight=(
                    SVG_SSIM_WEIGHT
                    if os.environ.get("VINCICODER_SVG_SSIM") == "1"
                    else 0.0
                ),
                render_pool=pool,
                structure=structure,
                structure_weight=STRUCTURE_WEIGHT if structure else 0.0,
            )
        finally:
            for image in owned_images:
                image.close()

    with ThreadPoolExecutor(concurrency) as pool, ThreadPoolExecutor(2) as chunks:
        futures = [
            chunks.submit(score_chunk, two_d[start : start + chunk], pool)
            for start in range(0, len(two_d), chunk)
        ]
        try:
            results = [row for future in futures for row in future.result()]
        except BaseException:
            for future in futures:
                future.cancel()
            raise

    scored = pending.result() if pending else {}
    background.shutdown()
    flat = iter(results)
    merged = [scored.get(index) or next(flat) for index in range(len(reward_inputs))]
    mask_render_failures(merged, reward_inputs)
    out = aggregate(
        merged, reward_inputs, os.environ.get("VINCICODER_REWARD_AGGREGATION", "sum")
    )
    print(
        json.dumps({"reward_routes": routes(out, reward_inputs, three_d)}), flush=True
    )
    if os.environ.get("VINCICODER_REWARD_DUMP") == "1":
        dump(out, reward_inputs, three_d)
    return out


def route(problem: str, three_d: bool) -> str:
    """A rollout's reward route: 3d, r, fcb_latex, fcb_python or 2d (the driver
    log and tricoder.training.advantage share it)."""
    from tricoder.rewards.reward import (
        FCB_LATEX_PROMPT,
        FCB_PYTHON_PROMPT,
        R_PROMPT,
    )

    if three_d:
        return "3d"
    for name, pattern in (
        ("r", R_PROMPT),
        ("fcb_latex", FCB_LATEX_PROMPT),
        ("fcb_python", FCB_PYTHON_PROMPT),
    ):
        if pattern.search(problem):
            return name
    return "2d"


def routes(results: list[dict], records: list[dict], three_d) -> dict:
    """Per-route means of one reward call, for the driver log (EasyR1 logs only
    batch means): 3D, R, FigCodeBench-worded LaTeX, and the ViRL 2D rows.

    Stage-2 normalization diagnostics (2026-10-22), given EasyR1's response
    lengths and whole groups: mean response tokens, and over the route's groups
    the share whose scores are all equal (zero_std, no gradient), whose sample
    std is below 0.01 (small_std: GRPO divides by that std) and the median std.
    Collapse sentinel: all_fail, the share of groups where
    no rollout executed."""
    grouped: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        name = route(record.get("problem", ""), index in three_d)
        grouped.setdefault(name, []).append(index)
    summary = {}
    for name, indices in grouped.items():
        rows = [results[i] for i in indices]
        summary[name] = {
            "n": len(rows),
            **{
                key: sum(row[key] for row in rows) / len(rows)
                for key in rows[0]
                if all(isinstance(row.get(key), (int, float)) for row in rows)
            },
        }
        lengths = [records[i].get("response_length") for i in indices]
        if all(isinstance(length, int) for length in lengths):
            summary[name]["tokens"] = sum(lengths) / len(lengths)
        for key in ("structure", "part", "silhouette", "swd"):
            # Structure terms and the 3D part / silhouette / swd terms: only the
            # rows with a reference carry one.
            terms = [row[key] for row in rows if key in row]
            if terms:
                summary[name].update(
                    {key: sum(terms) / len(terms), key + "_n": len(terms)}
                )
        groups: dict[str, list[float]] = {}
        executed: dict[str, list[float]] = {}
        for i in indices:
            groups.setdefault(group_id(records[i]), []).append(raw_score(results[i]))
            executed.setdefault(group_id(records[i]), []).append(
                results[i].get("execution", 0.0)
            )
        stds = [statistics.stdev(v) for v in groups.values() if len(v) > 1]
        if stds:
            summary[name].update(
                groups=len(stds),
                zero_std=sum(std == 0 for std in stds) / len(stds),
                small_std=sum(std < 0.01 for std in stds) / len(stds),
                std_median=statistics.median(stds),
                all_fail=sum(max(v) == 0 for v in executed.values() if len(v) > 1)
                / len(stds),
            )
    return summary


def mask_render_failures(results: list[dict], records: list[dict]) -> None:
    """A rollout whose render got no sandbox answer
    is not a wrong program. Its overall becomes the mean of its group's other
    rollouts, so GRPO gives it zero advantage instead of a format-only penalty."""
    groups: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        groups.setdefault(group_id(record), []).append(index)
    for members in groups.values():
        failed = [i for i in members if results[i].get("infra_failed")]
        rest = [
            results[i]["overall"] for i in members if not results[i].get("infra_failed")
        ]
        if failed and rest:
            for i in failed:
                results[i] = {**results[i], "overall": sum(rest) / len(rest)}


def group_id(record: dict) -> str:
    """A prompt's rollouts share (problem, ground_truth); see aggregate()."""
    key = json.dumps([record.get("problem"), str(record.get("ground_truth"))])
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def raw_score(row: dict) -> float:
    return row.get("raw_overall", row["overall"])  # gdpo replaces overall


def dump(results: list[dict], records: list[dict], three_d) -> None:
    """VINCICODER_REWARD_DUMP=1 (normalization diagnostics): each rollout's
    route, group, raw score and response tokens, 64 per driver-log line."""
    rows = [
        [
            route(record.get("problem", ""), index in three_d),
            group_id(record),
            raw_score(result),
            record.get("response_length"),
        ]
        for index, (result, record) in enumerate(zip(results, records))
    ]
    for start in range(0, len(rows), 64):
        print(json.dumps({"reward_dump": rows[start : start + 64]}), flush=True)


def gdpo(rows: list[dict]) -> list[float]:
    """GDPO advantages of one group (AesCode eq. 3; GDPO, arXiv:2601.05242):
    each channel normalized over the rollouts it applies to, then averaged over
    a rollout's applicable channels. Format applies to all, execution to
    formatted programs, visual (accuracy) to executed ones."""
    channels = (
        ("format", lambda row: True),
        ("execution", lambda row: row["format"] == 1),
        ("accuracy", lambda row: row["execution"] == 1),
    )
    sums, counts = [0.0] * len(rows), [0] * len(rows)
    for key, applies in channels:
        members = [i for i, row in enumerate(rows) if applies(row)]
        if not members:
            continue
        values = [rows[i][key] for i in members]
        mean = sum(values) / len(values)
        std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
        for i in members:
            sums[i] += (rows[i][key] - mean) / (std + 1e-6)
            counts[i] += 1
    return [total / count for total, count in zip(sums, counts)]


def aggregate(results: list[dict], records: list[dict], mode: str) -> list[dict]:
    """ "sum" keeps the ViRL scalar; "gdpo" makes overall the GDPO advantage
    (GRPO then standardizes each group again). Both add raw_overall and
    gdpo_sign_flip: whether GDPO gives the rollout the opposite advantage sign
    to the scalar. A prompt's rollouts share (problem, ground_truth); EasyR1
    reorders the batch before scoring (_balance_batch), so they are grouped by
    that key, not by position. Identical rows in one batch share a group."""
    if mode not in ("sum", "gdpo"):
        raise ValueError("VINCICODER_REWARD_AGGREGATION must be sum or gdpo")
    groups: dict[tuple, list[int]] = {}
    for index, record in enumerate(records):
        groups.setdefault((record["problem"], record["ground_truth"]), []).append(index)
    if any(len(indices) < 2 for indices in groups.values()):
        if mode == "gdpo":
            raise ValueError("GDPO needs every prompt's group of rollouts")
        return results
    out = list(results)
    for indices in groups.values():
        rows = [results[i] for i in indices]
        mean = sum(row["overall"] for row in rows) / len(rows)
        for index, row, advantage in zip(indices, rows, gdpo(rows)):
            out[index] = {
                **row,
                "overall": advantage if mode == "gdpo" else row["overall"],
                "raw_overall": row["overall"],
                "gdpo_sign_flip": float(advantage * (row["overall"] - mean) < 0),
            }
    return out


def _part_references(path: str) -> dict:
    """{instance: (cloud, part points, part offsets, part weights)} from the
    part-term table (packed by a separate preprocessing tool that is not part of this release)."""
    import numpy as np

    with np.load(path) as data:
        table = {key: data[key] for key in data.files}
    references = {}
    for i, name in enumerate(table["names"].tolist()):
        first, last = table["part_bounds"][i : i + 2]
        offsets = table["offsets"][first : last + 1]
        references[name] = (
            table["clouds"][i],
            table["points"][offsets[0] : offsets[-1]],
            offsets - offsets[0],
            table["weights"][first:last],
        )
    return references


def _three_d_runtime(settings: dict):
    """(official strip_code_fence, sandbox Blender render, reference geometry or
    None, part references or None), loaded once per worker. VINCICODER_3D_GEOMETRY
    (geometry term) names the reference surface samples (an .npz of instance
    names and points); the render then also exports each program's GLB.
    VINCICODER_3D_PARTS (text-to-3D part-term ablation) names the part table."""
    global _THREE_D
    with _LOCK:
        if _THREE_D is None or _THREE_D[0] != os.getpid():
            import importlib.util

            root = settings.get("threedcb_root")
            if root is None:
                raise ValueError("3D records need VINCICODER_3DCB_ROOT (sandbox backend)")
            from tricoder.rewards import reward_3d
            from tricoder.sandbox import blender as blender_sandbox

            # core/inputs.py imports only ast, re and pathlib.
            spec = importlib.util.spec_from_file_location(
                "threedcb_inputs", root / "core" / "inputs.py"
            )
            inputs = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(inputs)
            geometry = None
            if os.environ.get("VINCICODER_3D_GEOMETRY"):
                import numpy as np

                with np.load(os.environ["VINCICODER_3D_GEOMETRY"]) as data:
                    geometry = dict(zip(data["names"].tolist(), data["points"]))
            parts = None
            if os.environ.get("VINCICODER_3D_PARTS"):
                parts = _part_references(os.environ["VINCICODER_3D_PARTS"])
            render = reward_3d.sandbox_render(
                settings["sandbox_cli"],
                blender_sandbox.load_tools(root),
                export=geometry is not None or parts is not None,
                parts=parts is not None,
            )
            _THREE_D = (os.getpid(), inputs.strip_code_fence, render, geometry, parts)
        return _THREE_D[1:]


def _score_three_d(records: dict, settings: dict, scorer) -> dict:
    """{index: reward} for 3D records; renders run concurrently, then scoring."""
    from PIL import Image
    from tricoder.rewards import reward_3d
    from tricoder.sandbox.errors import RenderInfrastructureError

    strip, render, geometry, parts = _three_d_runtime(settings)
    silhouette = os.environ.get("VINCICODER_3D_SILHOUETTE") == "1"
    # swd geometry ablation: every 3D row with a geometry reference.
    swd = os.environ.get("VINCICODER_3D_SWD") == "1"
    references, silhouettes = {}, {}
    for index, record in records.items():
        if not all(isinstance(record.get(key), str) for key in ("problem", "response")):
            raise ValueError("EasyR1 inputs require string problem and response")
        folder = (
            settings["image_dir"] / json.loads(record["ground_truth"])["references"]
        ).resolve(strict=True)
        if not folder.is_relative_to(settings["image_dir"]):
            raise ValueError("3D reference views must remain within data.image_dir")
        references[index] = {}
        for view in reward_3d.VIEWS:
            with Image.open(folder / view) as image:
                references[index][view] = image.convert("RGB")
                # Image-to-3D silhouette ablation: image rows carry <image>.
                if silhouette and "<image>" in record["problem"]:
                    silhouettes.setdefault(index, []).extend(
                        reward_3d.masks_of([image])
                    )
    programs = {
        index: reward_3d.program_of(record["response"], strip)
        for index, record in records.items()
    }
    jobs = [(index, program) for index, program in programs.items() if program]

    def attempt(job):
        try:
            return render(job[1])
        except RenderInfrastructureError as error:  # after blender_sandbox's retries
            return error

    with ThreadPoolExecutor(render_concurrency()) as pool:
        views = dict(zip([index for index, _ in jobs], pool.map(attempt, jobs)))
    # A program that still gets no sandbox answer after every retry while the rest
    # of the batch renders (stage-2 run 2026-10-19: "RECV_EOF ... after 199871ms"
    # on 1 of ~400 Blender programs) is scored as not rendered; more than 2% of a
    # batch means the service, which stops training as before.
    failed = {
        i: v for i, v in views.items() if isinstance(v, RenderInfrastructureError)
    }
    if len(failed) > max(1, len(jobs) // 50):
        raise next(iter(failed.values()))
    if failed:
        print(
            json.dumps(
                {
                    "three_d_unanswered": len(failed),
                    "renders": len(jobs),
                    "errors": [str(error)[:300] for error in failed.values()],
                }
            ),
            flush=True,
        )
        # Audit: each masked rollout's program,
        # so it can be re-run in sandbox to check the fault was not the program's own
        # timeout or memory (at most 2% of a batch get here).
        for index, error in failed.items():
            print(
                json.dumps(
                    {
                        "masked_rollout": {
                            "group": group_id(records[index]),
                            "route": "3d",
                            "error": str(error)[:1000],
                            "program": programs[index],
                        }
                    }
                ),
                flush=True,
            )
        views = {i: None if i in failed else v for i, v in views.items()}
    scored = {}
    for index, record in records.items():
        # An instance without reference geometry keeps the visual-only reward
        # (all of its group's rollouts alike).
        name = Path(json.loads(record["ground_truth"])["references"]).name
        reference = None if geometry is None else geometry.get(name)
        # The part term is text-to-3D only: image rows carry <image> in the prompt.
        text = "<image>" not in record["problem"]
        value = reward_3d.score(
            record["response"],
            references[index],
            strip=strip,
            render=lambda _program, index=index: views.get(index),
            scorer=scorer,
            geometry=None if reference is None else reference.astype("float32"),
            device=settings["reward_device"],
            parts=parts.get(name) if parts is not None and text else None,
            silhouette=silhouettes.get(index),
            swd_term=swd and reference is not None,
        )
        scored[index] = {
            "overall": value["overall"],
            "format": value["format"],
            "accuracy": value["visual"],
            "execution": value["executed"],
            "infra_failed": float(index in failed),
            **({"fscore": value["fscore"]} if "fscore" in value else {}),
            **({"part": value["part"]} if "part" in value else {}),
            **({"silhouette": value["silhouette"]} if "silhouette" in value else {}),
            **({"swd": value["swd"]} if "swd" in value else {}),
        }
    return scored
