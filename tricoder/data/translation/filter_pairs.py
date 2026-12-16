"""Offline filter for the R plotting-data pilot (tricoder/data/rplot_pilot.py;
--pilot tricoder.data.tikz_pilot for the LaTeX figure pilot, whose program also
stands in for "the R program" below): render similarity, FigCodeBench dedup,
then the kept pairs.

Inputs:
- the pilot's eval output: generations.jsonl, scores.jsonl, renders.tar;
- a replay of that output (replay_renders.py), with its own renders.tar;
- its sources: sources.jsonl, images.tar;
- FigCodeBench-data/ (every language, collection and variant);
- the 2D visual reward's DINOv2-large directory (dinov2-large in
  configs/dino_asset_manifest.json).

A candidate is a row that executed, drew a non-blank image and breaks no rule
(the pilot's violations(), rerun here so rule fixes apply to recorded output). A candidate is kept when all of these hold:
- similar: DINOv2 cosine between the render and its source chart >= SIMILAR.
  Set on the pilot by inspection: below 0.65 most renders lost their marks
  (bars or points not drawn, empty panels) or turned a 3D chart into a 2D one;
  above it most differ from the source only in style.
- reproduced: the replay drew the same pixels in a fresh sandbox
  (Fin-Thinker's clean-state replay). This drops programs whose output changes
  from run to run: random data without set.seed(), Sys.time(), jitter, and,
  most often on the pilot, ggrepel labels without a seed.
- data kept: when the source program has at least VALUES_MIN data values, the R
  program contains at least VALUES_RECALL of them (AesCode's data-value check).
  A chart can look like its source while its numbers are made up. Data values
  are the numbers in the source's literal [...] lists of three or more numbers,
  minus evenly spaced lists (positions, years), which R writes as 1:n or seq(),
  and layout boxes (rect=, add_axes(), set_position()).
- not a FigCodeBench overlap. An overlap is either case below:
  - the source chart or the render is the same image as a FigCodeBench one:
    within PHASH_BITS (64-bit pHash) and at DINOv2 cosine >= DUPLICATE;
  - the R program or the source program shares >= CODE_SHARE of its 10-token
    n-grams with one FigCodeBench program.
  Image similarity cannot find the same chart drawn by another program: a
  faithful R render scores a median 0.89 against its own source, while
  different charts of one type reach 0.975. On the pilot, the looser rule
  (6 bits or 0.95) flagged 12% of candidates, and every flag inspected was
  only the same chart type.
FigCodeBench is used only for this dedup; it never selects or tunes anything.
One kept pair in 20, chosen by id hash, is the dev split.

Writes OUTPUT/pairs.jsonl (every row with its signals and decision) and
OUTPUT/summary.json. With --feature-cache NPZ, DINOv2 features are looked up by
image sha256 first (embed()), so images embedded beforehand, e.g. R0's renders
while R1 and R2 run, are not embedded again.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib
import io
import json
import re
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image
from tricoder.eval.figcodebench import code_of

PHASH_BITS = 2
DUPLICATE = 0.98
SIMILAR = 0.65
CODE_SHARE = 0.5
NGRAM = 10
TOKEN = re.compile(r"[A-Za-z_][\w.]*|\d+(?:\.\d+)?|\S")
CODE_SUFFIXES = (".py", ".R", ".tex", ".m")
VALUES_MIN = 4
VALUES_RECALL = 0.9
# Unambiguous digits (no "\d+\.?\d*"), so a long list that is not all numbers
# fails in linear time instead of backtracking for hours.
NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
LITERAL = re.compile(r"(?<![\w.])" + NUMBER)
# A [...] list of nothing but three or more numbers.
DATA_LIST = re.compile(
    r"\[\s*-?" + NUMBER + r"(?:\s*,\s*-?" + NUMBER + r"){2,}\s*,?\s*\]"
)
LAYOUT = re.compile(r"(?:\brect\s*=|add_axes\(|set_position\()\s*$")
_k = np.arange(32)
# Orthonormal DCT-II: pHash keeps the 8 x 8 lowest frequencies of a 32 x 32 gray.
DCT = np.sqrt(2 / 32) * np.cos(np.pi * (2 * _k[None, :] + 1) * _k[:, None] / 64)
DCT[0] /= np.sqrt(2)
Image.MAX_IMAGE_PIXELS = None  # FigCodeBench figures go up to 146 MP


def phash(image: Image.Image) -> int:
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    low = (DCT @ np.asarray(gray, dtype=np.float64) @ DCT.T)[:8, :8].ravel()
    return int("".join("1" if bit else "0" for bit in low > np.median(low)), 2)


def nearest_hash(value: int, hashes: list[int]) -> tuple[int, int]:
    """(Hamming distance, index) of the closest hash."""
    return min(((value ^ other).bit_count(), i) for i, other in enumerate(hashes))


def ngrams(code: str) -> set[tuple[str, ...]]:
    tokens = TOKEN.findall(code)
    return {tuple(tokens[i : i + NGRAM]) for i in range(len(tokens) - NGRAM + 1)}


def code_index(codes: dict[str, str]) -> dict[tuple[str, ...], set[str]]:
    index = collections.defaultdict(set)
    for name, code in codes.items():
        for gram in ngrams(code):
            index[gram].add(name)
    return index


def code_share(code: str, index: dict) -> tuple[float, str | None]:
    """The largest share of the program's n-grams found in one indexed program."""
    grams = ngrams(code)
    counts = collections.Counter(name for gram in grams for name in index.get(gram, ()))
    if not counts:
        return 0.0, None
    name, shared = counts.most_common(1)[0]
    return round(shared / len(grams), 4), name


def data_values(source: str, program: str) -> dict:
    """How many data values the source program has, and the share of them that
    appear as number literals in the R program (None without data values)."""
    values = set()
    for match in DATA_LIST.finditer(source):
        if LAYOUT.search(source[max(0, match.start() - 40) : match.start()]):
            continue
        numbers = [
            float(re.sub(r"\s", "", text))
            for text in re.findall(r"-?\s*" + NUMBER, match.group())
        ]
        steps = np.diff(numbers)
        if not np.allclose(steps, steps[0]):
            values.update(abs(number) for number in numbers)
    found = values & {float(text) for text in LITERAL.findall(program)}
    recall = round(len(found) / len(values), 4) if values else None
    return {"values": len(values), "recall": recall}


def same_pixels(png: bytes, other: bytes | None) -> bool:
    if other is None:
        return False
    return np.array_equal(
        np.asarray(Image.open(io.BytesIO(png))),
        np.asarray(Image.open(io.BytesIO(other))),
    )


def features(items: list, model_dir: Path, batch: int = 32):
    """(L2-normalized DINOv2 CLS embeddings, pHashes) of image paths or PNG
    bytes, each decoded once. Preprocessing and CLS are the 2D reward's, on one
    224 x 224 view instead of its 448 px tiles."""
    import torch
    from tricoder.rewards.reward import (
        build_transform,
        extract_cls_features,
        MAX_PIXELS,
    )
    from transformers import AutoModel

    transform = build_transform(224)
    model = AutoModel.from_pretrained(model_dir).eval()
    vectors, hashes = [], []
    with torch.inference_mode():
        for start in range(0, len(items), batch):
            chunk = [
                Image.open(
                    item if isinstance(item, Path) else io.BytesIO(item)
                ).convert("RGB")
                for item in items[start : start + batch]
            ]
            for image in chunk:
                # The reward refuses images over MAX_PIXELS (FigCodeBench has some).
                if image.width * image.height > MAX_PIXELS:
                    image.thumbnail((4096, 4096))
            hashes += [phash(image) for image in chunk]
            pixels = torch.from_numpy(np.stack([transform(image) for image in chunk]))
            cls = extract_cls_features(model, pixels)
            vectors.append(torch.nn.functional.normalize(cls, dim=-1).numpy())
    if not items:
        return np.zeros((0, 1), np.float32), []
    return np.concatenate(vectors).astype(np.float32), hashes


def figcodebench(root: Path) -> tuple[list[Path], dict[str, str]]:
    images = sorted(p for p in root.glob("*/*/image_*/**/*.png") if p.is_file())
    codes = {
        p.relative_to(root).as_posix(): p.read_text(errors="replace")
        for p in sorted(root.glob("*/*/code_*/**/*"))
        if p.suffix in CODE_SUFFIXES and p.is_file()
    }
    return images, codes


def cached_features(
    paths: list[Path], root: Path, model_dir: Path, model_sha256: str, cache: Path
):
    names = [p.relative_to(root).as_posix() for p in paths]
    if cache.is_file():
        stored = np.load(cache)
        if list(stored["names"]) == names and str(stored["model"]) == model_sha256:
            return stored["embeddings"], [int(h) for h in stored["hashes"]]
    embeddings, hashes = features(paths, model_dir)
    np.savez(
        cache,
        model=np.array(model_sha256),
        names=np.array(names),
        embeddings=embeddings,
        hashes=np.array(hashes, dtype=np.uint64),
    )
    return embeddings, hashes


def embed(items: list, model_dir: Path, cache: Path | None = None):
    """features(), through an npz cache keyed by image sha256 and the model's
    weights when cache is given: only images it lacks are embedded, then added."""
    if cache is None:
        return features(items, model_dir)
    model = hashlib.sha256((model_dir / "model.safetensors").read_bytes()).hexdigest()
    data = [item.read_bytes() if isinstance(item, Path) else item for item in items]
    keys = [hashlib.sha256(item).hexdigest() for item in data]
    stored = {}
    if cache.is_file():
        npz = np.load(cache)
        if str(npz["model"]) == model:
            stored = dict(
                zip(npz["keys"], zip(npz["embeddings"], map(int, npz["hashes"])))
            )
    missing = {key: item for key, item in zip(keys, data) if key not in stored}
    if missing:
        vectors, hashes = features(list(missing.values()), model_dir)
        stored.update(zip(missing, zip(vectors, hashes)))
        temporary = cache.with_name(cache.name + ".tmp.npz")
        np.savez(
            temporary,
            model=np.array(model),
            keys=np.array(list(stored)),
            embeddings=np.stack([vector for vector, _ in stored.values()]),
            hashes=np.array([value for _, value in stored.values()], dtype=np.uint64),
        )
        temporary.replace(cache)
    if not keys:
        return np.zeros((0, 1), np.float32), []
    vectors = np.stack([stored[key][0] for key in keys]).astype(np.float32)
    return vectors, [stored[key][1] for key in keys]


def tar_images(path: Path) -> dict[str, bytes]:
    with tarfile.open(path) as archive:
        return {
            Path(m.name).name: archive.extractfile(m).read()
            for m in archive
            if m.isfile()
        }


def decide(row: dict) -> dict:
    """The keep decision from a row's signals (see the module docstring)."""
    reasons = [
        f"{side}:image"
        for side in ("source", "render")
        if side in row["fcb"]
        and row["fcb"][side]["phash_bits"] <= PHASH_BITS
        and row["fcb"][side]["cosine"] >= DUPLICATE
    ] + [
        f"{side}:ngram"
        for side in ("source_code", "r_code")
        if row["fcb"][side]["share"] >= CODE_SHARE
    ]
    similar = row.get("similarity", -1.0) >= SIMILAR
    data = row.get("data", {})
    data_kept = data.get("values", 0) < VALUES_MIN or data["recall"] >= VALUES_RECALL
    keep = (
        row["candidate"]
        and similar
        and row.get("reproduced", False)
        and data_kept
        and not reasons
    )
    digest = int(hashlib.sha256(row["id"].encode()).hexdigest(), 16)
    return {
        "overlap": reasons,
        "similar": similar,
        "data_kept": data_kept,
        "keep": keep,
        "split": ("dev" if digest % 20 == 0 else "train") if keep else None,
    }


def quantiles(values: list[float]) -> dict:
    if not values:
        return {}
    points = np.quantile(np.array(values), [0.1, 0.25, 0.5, 0.75, 0.9])
    return dict(zip(("p10", "p25", "p50", "p75", "p90"), map(float, points.round(4))))


def nearest(vector, hash_value, embeddings, hashes, names) -> dict:
    bits, near = nearest_hash(hash_value, hashes)
    cosines = embeddings @ vector
    best = int(cosines.argmax())
    return {
        "phash_bits": bits,
        "phash_match": names[near],
        "cosine": round(float(cosines[best]), 4),
        "cosine_match": names[best],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--replay-dir", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--figcodebench", type=Path, required=True)
    parser.add_argument("--dinov2", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", default="tricoder.data.rplot_pilot")
    parser.add_argument("--feature-cache", type=Path)
    args = parser.parse_args()
    pilot = importlib.import_module(args.pilot)
    args.output.mkdir(parents=True)

    def lines(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    sources = {row["id"]: row for row in lines(args.sources / "sources.jsonl")}
    scores = lines(args.eval_dir / "scores.jsonl")
    generations = lines(args.eval_dir / "generations.jsonl")
    if [s["id"] for s in scores] != [g["id"] for g in generations]:
        raise ValueError("scores and generations differ in rows")
    source_png = tar_images(args.sources / "images.tar")
    renders = tar_images(args.eval_dir / "renders.tar")
    replayed = tar_images(args.replay_dir / "renders.tar")

    fcb_images, fcb_codes = figcodebench(args.figcodebench)
    model_sha256 = hashlib.sha256(
        (args.dinov2 / "model.safetensors").read_bytes()
    ).hexdigest()
    fcb_names = [p.relative_to(args.figcodebench).as_posix() for p in fcb_images]
    fcb_embeddings, fcb_hashes = cached_features(
        fcb_images, args.figcodebench, args.dinov2, model_sha256, args.cache
    )
    index = code_index(fcb_codes)
    charts, chart_hashes = embed(
        [source_png[sources[s["id"]]["image_name"]] for s in scores],
        args.dinov2,
        args.feature_cache,
    )
    drawn = [i for i, s in enumerate(scores) if s["executed"]]
    drawings, drawing_hashes = embed(
        [renders[f"{i:05d}_0.png"] for i in drawn], args.dinov2, args.feature_cache
    )
    position = {i: k for k, i in enumerate(drawn)}
    rows = []
    for i, (score, generation) in enumerate(zip(scores, generations)):
        program = code_of(generation["completion"])
        broken = pilot.violations(program)
        row = {
            "index": i,
            "id": score["id"],
            "violations": broken,
            "candidate": score["executed"]
            and not broken
            and score["ink"] >= pilot.BLANK_INK,
        }
        row["fcb"] = {
            "source": nearest(
                charts[i], chart_hashes[i], fcb_embeddings, fcb_hashes, fcb_names
            )
        }
        if i in position:
            k = position[i]
            row["similarity"] = round(float(drawings[k] @ charts[i]), 4)
            name = f"{i:05d}_0.png"
            row["reproduced"] = same_pixels(renders[name], replayed.get(name))
            row["fcb"]["render"] = nearest(
                drawings[k], drawing_hashes[k], fcb_embeddings, fcb_hashes, fcb_names
            )
        row["data"] = data_values(sources[score["id"]]["code"], program)
        for side, code in (
            ("source_code", sources[score["id"]]["code"]),
            ("r_code", program),
        ):
            share, match = code_share(code, index)
            row["fcb"][side] = {"share": share, "match": match}
        row.update(decide(row))
        rows.append(row)
    (args.output / "pairs.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )
    candidates = [row for row in rows if row["candidate"]]
    summary = {
        "thresholds": {
            "similar": SIMILAR,
            "duplicate_cosine": DUPLICATE,
            "phash_bits": PHASH_BITS,
            "code_share": CODE_SHARE,
            "ngram": NGRAM,
            "values_min": VALUES_MIN,
            "values_recall": VALUES_RECALL,
        },
        "dinov2_sha256": model_sha256,
        "figcodebench": {"images": len(fcb_images), "programs": len(fcb_codes)},
        "rows": len(rows),
        "pilot_candidates": sum(score["candidate"] for score in scores),
        "candidates": len(candidates),
        "similar_candidates": sum(row["similar"] for row in candidates),
        "reproduced_candidates": sum(row["reproduced"] for row in candidates),
        "data_checked_candidates": sum(
            row["data"]["values"] >= VALUES_MIN for row in candidates
        ),
        "data_kept_candidates": sum(row["data_kept"] for row in candidates),
        "overlap_rows": sum(bool(row["overlap"]) for row in rows),
        "overlap_candidates": sum(bool(row["overlap"]) for row in candidates),
        "overlap_reasons": dict(
            collections.Counter(r for row in rows for r in row["overlap"])
        ),
        "kept": sum(row["keep"] for row in rows),
        "kept_dev": sum(row["split"] == "dev" for row in rows),
        "similarity_candidates": quantiles([row["similarity"] for row in candidates]),
        "data_recall_checked": quantiles(
            [
                row["data"]["recall"]
                for row in candidates
                if row["data"]["values"] >= VALUES_MIN
            ]
        ),
        "source_fcb_cosine": quantiles(
            [row["fcb"]["source"]["cosine"] for row in rows]
        ),
        "source_fcb_phash_bits": quantiles(
            [row["fcb"]["source"]["phash_bits"] for row in rows]
        ),
        "source_code_share": quantiles(
            [row["fcb"]["source_code"]["share"] for row in rows]
        ),
        "r_code_share": quantiles([row["fcb"]["r_code"]["share"] for row in rows]),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
