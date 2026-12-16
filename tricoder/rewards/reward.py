# Portions adapted from VinciCoder / EasyR1, Copyright 2024 Bytedance Ltd.
# and/or its affiliates, Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0
# Upstream revision: 6367f85.

"""Bounded adapter for the pinned VinciCoder ViRL visual reward.

Rendering is disabled unless the caller supplies a sandboxed ``render(language,
code) -> PIL.Image | None`` callback. This module never executes generated code.
``scorer(original_images, generated_images)`` is injectable and returns one
finite score in [0, 1] per pair. Torch/Transformers and local model weights are
loaded only when visual inference is requested; CPU is the default device.

Preprocessing follows third_party/VinciCoder/examples/reward_function/vincicoder.py,
including its set-then-area-sort aspect ratios and PIL default tile resampling.
The classifier is unnecessary: its hidden_states are the backbone's encoder
states, before the backbone's extra final layer norm. Cosine math uses float32.
Scorer inputs round through BF16 before conversion to the backbone's dtype,
matching the upstream classifier's BF16-input/FP32-weight embedding path.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 448
MAX_TILES = 12  # A thumbnail can add a thirteenth tile.
MAX_PIXELS = 83_000_000
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models/dinov2-large"
LANGUAGE_PRIORITY = ("svg", "html", "python", "latex", "mermaid", "tikz")
RENDER_LANGUAGES = frozenset(
    ("svg", "html", "python", "latex", "r", "fcb_latex", "fcb_python")
)
# Ours, not upstream: R plotting prompts ask for "R code" (the R training rows and
# FigCodeBench R) and are answered in ```r fences. LaTeX and Python prompts in
# FigCodeBench's own wording (the TikZ and Python RL problems) render as
# FigCodeBench does ("fcb_latex": XeLaTeX; "fcb_python": its Python worker, which
# keeps the program's figsize), not as the ViRL rows. Every other prompt keeps
# the upstream language selection.
R_PROMPT = re.compile(r"\bR code\b")
R_FENCE = re.compile(r"```[rR]\b\s*(.*?)\s*```", re.DOTALL)
FCB_LATEX_PROMPT = re.compile(
    r"I found a very nice figure in a paper.*?corresponding LaTeX code", re.DOTALL
)
FCB_PYTHON_PROMPT = re.compile(
    r"I found a very nice figure in a paper.*?corresponding Python code", re.DOTALL
)


def _positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_image(image: Image.Image) -> None:
    if not isinstance(image, Image.Image):
        raise ValueError("Expected a PIL image")
    width, height = image.size
    if width < 1 or height < 1 or width * height > MAX_PIXELS:
        raise ValueError("Image dimensions are empty or exceed MAX_PIXELS")
    image.load()


def find_closest_aspect_ratio(
    aspect_ratio: float,
    target_ratios: Sequence[tuple[int, int]],
    width: int,
    height: int,
    image_size: int,
) -> tuple[int, int]:
    """Preserve the upstream strict area tie break and ratio iteration order."""
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        ratio_diff = abs(aspect_ratio - ratio[0] / ratio[1])
        if ratio_diff < best_ratio_diff:
            best_ratio_diff, best_ratio = ratio_diff, ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(
    image: Image.Image,
    min_num: int = 1,
    max_num: int = MAX_TILES,
    image_size: int = IMAGE_SIZE,
    use_thumbnail: bool = False,
) -> list[Image.Image]:
    _validate_image(image)
    for value, name in (
        (min_num, "min_num"),
        (max_num, "max_num"),
        (image_size, "image_size"),
    ):
        _positive_int(value, name)
    if min_num > max_num or max_num > MAX_TILES:
        raise ValueError("Tile bounds must satisfy 1 <= min_num <= max_num <= 12")
    width, height = image.size
    # Do not add a secondary sort key: upstream preserves set iteration on ties.
    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    )
    target_ratios = sorted(target_ratios, key=lambda ratio: ratio[0] * ratio[1])
    columns, rows = find_closest_aspect_ratio(
        width / height, target_ratios, width, height, image_size
    )
    resized = image.resize((image_size * columns, image_size * rows))
    tiles = []
    for index in range(columns * rows):
        left, top = (index % columns) * image_size, (index // columns) * image_size
        tiles.append(resized.crop((left, top, left + image_size, top + image_size)))
    if use_thumbnail and len(tiles) != 1:
        tiles.append(image.resize((image_size, image_size)))
    return tiles


def build_transform(
    input_size: int = IMAGE_SIZE,
) -> Callable[[Image.Image], np.ndarray]:
    """Return a pure PIL/numpy RGB, bicubic, ImageNet-normalized CHW transform."""
    _positive_int(input_size, "input_size")

    def transform(image: Image.Image) -> np.ndarray:
        _validate_image(image)
        rgb = image.convert("RGB").resize(
            (input_size, input_size), Image.Resampling.BICUBIC
        )
        values = np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1) / np.float32(255)
        values = values - np.asarray(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
        values = values / np.asarray(IMAGENET_STD, dtype=np.float32)[:, None, None]
        return np.ascontiguousarray(values)

    return transform


def load_image(
    image: Image.Image, input_size: int = IMAGE_SIZE, max_num: int = MAX_TILES
):
    """Upstream tensor convenience API; importing Torch is deferred to this call."""
    import torch

    transform = build_transform(input_size)
    tiles = dynamic_preprocess(
        image, image_size=input_size, max_num=max_num, use_thumbnail=True
    )
    return torch.from_numpy(np.stack([transform(tile) for tile in tiles]))


def extract_cls_features(
    backbone: Any,
    pixel_values: Any,
    *,
    expected_hidden_size: int | None = None,
    expected_tokens: int | None = None,
):
    """Extract float32 pre-final-layernorm CLS, with an explicit shape contract."""
    import torch

    if (
        not isinstance(pixel_values, torch.Tensor)
        or pixel_values.ndim != 4
        or pixel_values.shape[1] != 3
        or any(size < 1 for size in pixel_values.shape)
        or not torch.isfinite(pixel_values).all()
    ):
        raise ValueError("pixel_values must be a finite, nonempty [N, 3, H, W] tensor")
    with torch.inference_mode():
        output = backbone(
            pixel_values=pixel_values, output_hidden_states=True, return_dict=True
        )
        states = getattr(output, "hidden_states", None)
        if not isinstance(states, (tuple, list)) or not states:
            raise ValueError(
                "Backbone must return output_hidden_states; no last_hidden_state fallback"
            )
        last = states[-1]
        if (
            not isinstance(last, torch.Tensor)
            or last.ndim != 3
            or last.shape[0] != pixel_values.shape[0]
            or last.shape[1] < 1
            or last.shape[2] < 1
            or (expected_tokens is not None and last.shape[1] != expected_tokens)
            or (
                expected_hidden_size is not None
                and last.shape[2] != expected_hidden_size
            )
        ):
            raise ValueError(
                "Final encoder hidden state must have shape [N, tokens, hidden_size]"
            )
        features = last[:, 0, :].float()
        if not torch.isfinite(features).all():
            raise ValueError("CLS features must be finite in float32")
        return features


def patch_mean_cosine(original_features: Any, generated_features: Any) -> float:
    """Float32 cosine, (similarity + 1) / 2, averaged over tiles including thumbnail."""
    with np.errstate(over="ignore", invalid="ignore"):
        original = np.asarray(original_features, dtype=np.float32)
        generated = np.asarray(generated_features, dtype=np.float32)
    if (
        original.ndim != 2
        or original.shape != generated.shape
        or any(size < 1 for size in original.shape)
        or not np.isfinite(original).all()
        or not np.isfinite(generated).all()
    ):
        raise ValueError(
            "Feature pairs must have matching finite, nonempty [tiles, hidden_size] shapes"
        )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        original_norm = np.sqrt(np.sum(original * original, axis=1, keepdims=True))
        generated_norm = np.sqrt(np.sum(generated * generated, axis=1, keepdims=True))
        if (
            not np.isfinite(original_norm).all()
            or not np.isfinite(generated_norm).all()
        ):
            raise ValueError("Feature norms overflow float32")
        original = original / np.maximum(original_norm, np.float32(1e-8))
        generated = generated / np.maximum(generated_norm, np.float32(1e-8))
        similarity = np.sum(original * generated, axis=1, dtype=np.float32)
        normalized = (similarity + np.float32(1)) / np.float32(2)
        score = float(np.mean(normalized, dtype=np.float32))
    if not math.isfinite(score):
        raise ValueError("Visual similarity must be finite")
    return min(1.0, max(0.0, score))


class DinoV2Scorer:
    """Lazy local DINOv2-large; at most max_tiles_per_batch tiles per forward.

    No device discovery, DataParallel, downloads, or GPU scheduling is performed.
    A caller may choose a device/dtype or inject a compatible backbone for tests.
    Images are handled pairwise, so inference storage does not grow with inputs.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        *,
        device: str = "cpu",
        dtype: Any = None,
        max_tiles_per_batch: int = 4,
        backbone: Any = None,
        hidden_size: int = 1024,
    ) -> None:
        _positive_int(max_tiles_per_batch, "max_tiles_per_batch")
        _positive_int(hidden_size, "hidden_size")
        self.model_path = Path(model_path)
        self.device, self.dtype = device, dtype
        self.max_tiles_per_batch, self.hidden_size = max_tiles_per_batch, hidden_size
        self._backbone = backbone
        self._ready = False

    def _get_backbone(self):
        if not self._ready:
            import torch

            if self._backbone is None:
                if not self.model_path.is_dir():
                    raise ValueError(
                        "DINO model_path must be an existing local directory"
                    )
                from transformers import AutoConfig, AutoModel

                path = str(self.model_path.resolve())
                manifest_path = (
                    Path(__file__).resolve().parents[2]
                    / "configs/dino_asset_manifest.json"
                )
                assets = json.loads(manifest_path.read_text())["assets"]
                asset = next(item for item in assets if item["id"] == "dinov2-large")
                if asset["revision"] != "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c":
                    raise ValueError("DINO revision differs from authorized snapshot")
                for entry in asset["model_payload_hashes"]:
                    if entry["path"] not in {"config.json", "model.safetensors"}:
                        continue
                    pinned = self.model_path / entry["path"]
                    if (
                        pinned.is_symlink()
                        or not pinned.is_file()
                        or pinned.stat().st_size != entry["size_bytes"]
                    ):
                        raise ValueError("DINO checkpoint size or path differs")
                    digest = hashlib.sha256()
                    with pinned.open("rb") as stream:
                        for block in iter(lambda: stream.read(8 * 1024**2), b""):
                            digest.update(block)
                    if digest.hexdigest() != entry["sha256"]:
                        raise ValueError("DINO checkpoint digest differs")
                config = AutoConfig.from_pretrained(
                    path, local_files_only=True, trust_remote_code=False
                )
                if (
                    config.model_type != "dinov2"
                    or config.hidden_size != 1024
                    or config.num_hidden_layers != 24
                    or config.patch_size != 14
                    or self.hidden_size != 1024
                ):
                    raise ValueError(
                        "Local checkpoint must be the pinned DINOv2-large backbone"
                    )
                self._backbone = AutoModel.from_pretrained(
                    path, local_files_only=True, trust_remote_code=False
                )
            self._backbone.to(device=self.device, dtype=self.dtype or torch.float32)
            self._backbone.eval()
            self._ready = True
        return self._backbone

    def _features(self, tiles: Sequence[Image.Image]) -> np.ndarray:
        import torch

        backbone = self._get_backbone()
        transform = build_transform()
        features = []
        for start in range(0, len(tiles), self.max_tiles_per_batch):
            values = np.stack(
                [
                    transform(tile)
                    for tile in tiles[start : start + self.max_tiles_per_batch]
                ]
            )
            # The pinned upstream classifier receives BF16 pixels, then its
            # embeddings cast them to the weight dtype. A direct FP32 input
            # skips that quantization and changes the visual reward.
            pixels = (
                torch.from_numpy(values)
                .to(device=self.device, dtype=torch.bfloat16)
                .to(dtype=next(backbone.parameters()).dtype)
            )
            cls = extract_cls_features(
                backbone,
                pixels,
                expected_hidden_size=self.hidden_size,
                expected_tokens=(IMAGE_SIZE // 14) ** 2 + 1,
            )
            features.append(cls.cpu().numpy())
        return np.concatenate(features, axis=0)

    def __call__(
        self,
        original_images: Sequence[Image.Image],
        generated_images: Sequence[Image.Image],
    ) -> list[float]:
        if len(original_images) != len(generated_images):
            raise ValueError("Original and generated image batch lengths must match")
        scores = []
        for original, generated in zip(original_images, generated_images):
            _validate_image(original)
            _validate_image(generated)
            generated = generated.convert("RGB").resize(
                original.size, Image.Resampling.BICUBIC
            )
            original_tiles = dynamic_preprocess(original, use_thumbnail=True)
            generated_tiles = dynamic_preprocess(generated, use_thumbnail=True)
            if len(original_tiles) != len(generated_tiles):
                raise ValueError("Original and generated tile counts must match")
            scores.append(
                patch_mean_cosine(
                    self._features(original_tiles), self._features(generated_tiles)
                )
            )
        return scores


def extract_code_names(prompt: str) -> list[str]:
    names = [name for name in LANGUAGE_PRIORITY if name in prompt.lower()]
    return names or ["python"]


def extract_code(
    language_name: str | None, response: str
) -> tuple[str | None, list[str]]:
    if not language_name:
        return None, []
    return language_name, re.findall(
        rf"```{re.escape(language_name)}\s*(.*?)\s*```", response, re.DOTALL
    )


def cal_format_reward(found_code_list: Sequence[str]) -> float:
    return float(bool(found_code_list))


SSIM_SIDE = 512  # long side SSIM compares at (bounds its CPU cost)


def _box_mean(x: np.ndarray, size: int) -> np.ndarray:
    """Mean of every size x size window that lies inside x (H, W, C)."""
    c = np.pad(x.cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0)))
    return (
        c[size:, size:] - c[:-size, size:] - c[size:, :-size] + c[:-size, :-size]
    ) / (size * size)


def ssim(original: Image.Image, generated: Image.Image) -> float:
    """SVG pixel term: skimage's
    structural_similarity defaults as UniSVG scores SSIM (7 x 7 uniform window,
    sample covariance, K1 0.01, K2 0.03, data range 255, mean over RGB and the
    windows inside the image), after resizing the render to the original and
    both to at most SSIM_SIDE px on the long side; clipped to [0, 1]."""
    scale = min(1.0, SSIM_SIDE / max(original.size))
    size = (
        max(1, round(original.width * scale)),
        max(1, round(original.height * scale)),
    )
    if min(size) < 7:
        return 0.0
    a, b = (
        np.asarray(image.convert("RGB").resize(size, Image.BICUBIC), dtype=np.float64)
        for image in (original, generated)
    )
    mean_a, mean_b = _box_mean(a, 7), _box_mean(b, 7)
    sample = 49 / 48
    var_a = sample * (_box_mean(a * a, 7) - mean_a**2)
    var_b = sample * (_box_mean(b * b, 7) - mean_b**2)
    cov = sample * (_box_mean(a * b, 7) - mean_a * mean_b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    value = (
        (2 * mean_a * mean_b + c1)
        * (2 * cov + c2)
        / ((mean_a**2 + mean_b**2 + c1) * (var_a + var_b + c2))
    ).mean()
    return float(min(max(value, 0.0), 1.0))


def fail_closed_render(language: str, code: str) -> None:
    """Parent integration must supply a renderer with its own sandbox and limits."""
    return None


def compute_score(
    reward_inputs: list[dict[str, Any]],
    format_weight: float = 0.1,
    *,
    scorer: (
        Callable[[Sequence[Image.Image], Sequence[Image.Image]], Sequence[float]] | None
    ) = None,
    render: Callable[[str, str], Image.Image | None] | None = None,
    batch_size: int = 16,
    render_concurrency: int = 1,
    ssim_weight: float = 0.0,
    render_pool: Executor | None = None,
    structure: (
        Callable[[Mapping, str, str], tuple[Image.Image | None, float | None] | None]
        | None
    ) = None,
    structure_weight: float = 0.0,
) -> list[dict[str, float]]:
    """Upstream keys/weights and execution=(visual != 0), with bounded scoring batches.

    Missing/invalid images, unsupported rendering languages, and callback render
    errors receive visual=0 while retaining format credit. Scorer contract errors
    (including lengths, nonfinite values, or scores outside [0, 1]) raise ValueError.
    TikZ prompts use LaTeX fences, exactly as in the pinned implementation; R
    prompts (ours) use r fences and render as language "r".
    Renders are independent jobs; `render_concurrency` overlaps them without
    changing order, scores or error handling. A shared `render_pool`, if given,
    runs them instead, so several calls can overlap their renders.
    `ssim_weight` (ours) moves that much of the visual weight from DINOv2 to
    ssim() on rendered SVG rows, which also report it as "ssim".
    `structure` (ours) renders a row itself when it returns (image, term)
    rather than None; a rendered row's non-None term then takes
    `structure_weight` of its visual score from DINOv2, reported as "structure".
    """
    if not isinstance(reward_inputs, list):
        raise ValueError("Input must be a list of dictionaries")
    if (
        not isinstance(format_weight, (int, float))
        or not math.isfinite(format_weight)
        or not 0 <= format_weight <= 1
    ):
        raise ValueError("format_weight must be finite and in [0, 1]")
    if (
        type(ssim_weight) not in (int, float)
        or not 0 <= ssim_weight <= 1 - format_weight
    ):
        raise ValueError("ssim_weight must be in [0, 1 - format_weight]")
    if type(structure_weight) not in (int, float) or not 0 <= structure_weight <= 1:
        raise ValueError("structure_weight must be in [0, 1]")
    _positive_int(batch_size, "batch_size")
    _positive_int(render_concurrency, "render_concurrency")
    renderer = render if render is not None else fail_closed_render
    results: list[dict[str, float]] = []
    pending: list[tuple[int, Image.Image, Image.Image, float | None, float | None]] = []

    def flush() -> None:
        nonlocal scorer
        if not pending:
            return
        if scorer is None:
            scorer = DinoV2Scorer()
        values = list(
            scorer([item[1] for item in pending], [item[2] for item in pending])
        )
        if len(values) != len(pending):
            raise ValueError("Scorer returned a mismatched number of visual scores")
        for (index, _, _, pixel, term), value in zip(pending, values):
            try:
                score = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "Visual scores must be finite numbers in [0, 1]"
                ) from exc
            if not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Visual scores must be finite numbers in [0, 1]")
            result = results[index]
            result["accuracy"] = score
            result["execution"] = float(score != 0)
            result["overall"] = (1 - format_weight) * score + format_weight * result[
                "format"
            ]
            if pixel is not None:
                result["ssim"] = pixel
                result["overall"] += ssim_weight * (pixel - score)
            if term is not None:
                result["structure"] = term
                result["overall"] += (
                    (1 - format_weight) * structure_weight * (term - score)
                )
        pending.clear()

    jobs: list[tuple[int, str, str, Any]] = []
    for reward_input in reward_inputs:
        if not isinstance(reward_input, dict) or not all(
            isinstance(reward_input.get(key), str) for key in ("problem", "response")
        ):
            raise ValueError(
                "Each input must be a dictionary with string problem and response"
            )
        if R_PROMPT.search(reward_input["problem"]):
            language, codes = "r", R_FENCE.findall(reward_input["response"])
        elif FCB_LATEX_PROMPT.search(reward_input["problem"]):
            language = "fcb_latex"
            _, codes = extract_code("latex", reward_input["response"])
        elif FCB_PYTHON_PROMPT.search(reward_input["problem"]):
            language = "fcb_python"
            _, codes = extract_code("python", reward_input["response"])
        else:
            language = extract_code_names(reward_input["problem"])[0]
            if language == "tikz":
                language = "latex"
            _, codes = extract_code(language, reward_input["response"])
        format_score = cal_format_reward(codes)
        results.append(
            {
                "overall": format_weight * format_score,
                "format": format_score,
                "accuracy": 0.0,
                "execution": 0.0,
            }
        )
        if not codes or language not in RENDER_LANGUAGES:
            continue
        multimodal = reward_input.get("multi_modal_data")
        images = multimodal.get("images") if isinstance(multimodal, Mapping) else None
        if not isinstance(images, (list, tuple)) or not images:
            continue
        jobs.append((len(results) - 1, language, codes[-1], images[0], reward_input))

    def render_one(job):
        index, language, code, original, reward_input = job
        term = None
        try:
            _validate_image(original)
            own = structure(reward_input, language, code) if structure else None
            if own is None:
                generated = renderer(language, code)
            else:
                generated, term = own
            _validate_image(generated)
        except Exception as error:
            from tricoder.sandbox.errors import RenderInfrastructureError

            if isinstance(error, RenderInfrastructureError):
                raise
            return None
        pixel = ssim(original, generated) if ssim_weight and language == "svg" else None
        return index, original, generated, pixel, term

    def consume(rendered):
        for item in rendered:
            if item is None:
                continue
            pending.append(item)
            if len(pending) == batch_size:
                flush()

    if render_pool is not None:
        consume(render_pool.map(render_one, jobs))
    elif render_concurrency == 1:
        consume(map(render_one, jobs))
    else:
        with ThreadPoolExecutor(max_workers=render_concurrency) as pool:
            consume(pool.map(render_one, jobs))
    flush()
    return results
