"""Heldout check of final training bundles (data pipeline): near-duplicates of
FigCodeBench and 3DCodeBench by filter_pairs.py's rules, on the rows as shipped
(after export and any failure-check rewrite).

- Images: each row's image against FigCodeBench's figures and 3DCodeBench's
  reference renders. A hit is the same sha256, or a pHash within PHASH_BITS
  together with a DINOv2 cosine >= DUPLICATE (filter_pairs' duplicate rule).
- Code: each target program against FigCodeBench's programs and 3DCodeBench's
  programs. A hit is a NGRAM-gram share >= CODE_SHARE.

Usage: python -m tricoder.data.translation.decontam BUNDLE [...] --figcodebench FCB_ROOT --cache NPZ
  --3dcodebench REF_ROOT --dinov2 MODEL_DIR [--feature-cache NPZ] --output OUT.json
REF_ROOT holds <case>/<case>.py and <case>/renders/*.png (the 3DCodeBench
references). --feature-cache is filter_pairs.embed()'s. Writes per bundle the
hit counts, the closest matches' quantiles and every hit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

try:
    from . import filter_pairs as fp
except ImportError:  # run as a script
    import tricoder.data.translation.filter_pairs as fp

from tricoder.eval.figcodebench import code_of


def bundle_rows(path: Path) -> tuple[list[dict], dict[str, bytes]]:
    records = [
        json.loads(line)["record"]
        for split in ("train", "validation")
        for line in (path / f"{split}.jsonl").read_text().splitlines()
    ]
    with tarfile.open(path / "images.tar") as archive:
        images = {m.name: archive.extractfile(m).read() for m in archive if m.isfile()}
    return records, images


def check(records, pngs, vectors, row_hashes, heldout) -> dict:
    """Hits of one bundle (rows, their images, DINOv2 vectors and pHashes)
    against one benchmark (names, embeddings, pHashes and sha256s of its
    images; its code index)."""
    names, embeddings, hashes, digests, index = heldout
    hits, cosines, shares = [], [], []
    for record, png, vector, value in zip(records, pngs, vectors, row_hashes):
        near = fp.nearest(vector, value, embeddings, hashes, names)
        share, match = fp.code_share(code_of(record["target_code"]), index)
        cosines.append(near["cosine"])
        shares.append(share)
        reasons = []
        if hashlib.sha256(png).hexdigest() in digests:
            reasons.append("image:sha256")
        if near["phash_bits"] <= fp.PHASH_BITS and near["cosine"] >= fp.DUPLICATE:
            reasons.append("image:near")
        if share >= fp.CODE_SHARE:
            reasons.append("code:ngram")
        if reasons:
            hits.append(
                {"sample_id": record["sample_id"], "reasons": reasons, **near}
                | {"code_share": share, "code_match": match}
            )
    return {
        "rows": len(records),
        "hits": len(hits),
        "image_cosine": fp.quantiles(cosines) | {"max": max(cosines, default=0.0)},
        "code_share": fp.quantiles(shares) | {"max": max(shares, default=0.0)},
        "hit_rows": hits,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--figcodebench", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--3dcodebench", dest="threed", type=Path, required=True)
    parser.add_argument("--dinov2", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model_sha256 = hashlib.sha256(
        (args.dinov2 / "model.safetensors").read_bytes()
    ).hexdigest()

    fcb_images, fcb_codes = fp.figcodebench(args.figcodebench)
    embeddings, hashes = fp.cached_features(
        fcb_images, args.figcodebench, args.dinov2, model_sha256, args.cache
    )
    fcb = (
        [p.relative_to(args.figcodebench).as_posix() for p in fcb_images],
        embeddings,
        hashes,
        {hashlib.sha256(p.read_bytes()).hexdigest() for p in fcb_images},
        fp.code_index(fcb_codes),
    )
    renders = sorted(args.threed.glob("*/renders/*.png"))
    programs = {p.parent.name: p.read_text() for p in args.threed.glob("*/*.py")}
    embeddings, hashes = fp.embed(renders, args.dinov2, args.feature_cache)
    threed = (
        [p.relative_to(args.threed).as_posix() for p in renders],
        embeddings,
        hashes,
        {hashlib.sha256(p.read_bytes()).hexdigest() for p in renders},
        fp.code_index(programs),
    )
    report = {
        "dinov2_sha256": model_sha256,
        "thresholds": {
            "phash_bits": fp.PHASH_BITS,
            "duplicate_cosine": fp.DUPLICATE,
            "code_share": fp.CODE_SHARE,
            "ngram": fp.NGRAM,
        },
        "figcodebench": {"images": len(fcb_images), "programs": len(fcb_codes)},
        "3dcodebench": {"renders": len(renders), "programs": len(programs)},
        "bundles": {},
    }
    for path in args.bundles:
        records, images = bundle_rows(path)
        pngs = [images[record["image_paths"][0]] for record in records]
        vectors, row_hashes = fp.embed(pngs, args.dinov2, args.feature_cache)
        report["bundles"][path.name] = {
            name: check(records, pngs, vectors, row_hashes, heldout)
            for name, heldout in (("figcodebench", fcb), ("3dcodebench", threed))
        }
    args.output.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                name: {bench: result["hits"] for bench, result in value.items()}
                for name, value in report["bundles"].items()
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
