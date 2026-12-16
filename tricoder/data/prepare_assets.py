#!/usr/bin/env python3
"""Download pinned public assets and publish payload-only, verified mirrors.

This is asset preparation, not training or benchmark execution. Dependencies are
imported only by the relevant actions; inspection helpers use the standard library.
"""

import argparse
import fnmatch
import hashlib
import json
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any


ASSETS: list[dict[str, Any]] = [
    {
        "id": "qwen3-vl-8b-instruct",
        "repo_id": "Qwen/Qwen3-VL-8B-Instruct",
        "revision": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
        "repo_type": "model",
        "local_path": "models/Qwen3-VL-8B-Instruct",
        "purpose": "Original 8B initialization for SFT, not a VinciCoder checkpoint",
    },
    {
        "id": "qwen25-vl-7b-instruct",
        "repo_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "repo_type": "model",
        "local_path": "models/Qwen2.5-VL-7B-Instruct",
        "purpose": "Original 7B paper initialization; no 7B training launch authorized",
    },
    {
        "id": "dinov2-large",
        "repo_id": "facebook/dinov2-large",
        "revision": "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
        "repo_type": "model",
        "local_path": "models/dinov2-large",
        "purpose": "DINOv2-L visual reward backbone; not a language-model judge",
    },
    {
        "id": "chartmimic",
        "repo_id": "ChartMimic/ChartMimic",
        "revision": "0c46ca5103b03fea520fb6e5b2d87c8a0372aaf1",
        "repo_type": "dataset",
        "local_path": "datasets/ChartMimic",
        "purpose": "Complete official archives and preview; direct-v2 case mapping still needs scorer verification",
    },
    {
        "id": "unisvg",
        "repo_id": "lili24/UniSVG",
        "revision": "0f702efb89f1f5d956b6cbcd6b834136f29449bd",
        "repo_type": "dataset",
        "local_path": "datasets/UniSVG",
        "purpose": "Complete release including test.json, png.zip and training JSON; ISVGEN is test-only",
    },
    {
        "id": "design2code",
        "repo_id": "SALT-NLP/Design2Code",
        "revision": "e2f61f6e9d9b5ee201b81d8e0ae4d37aa13f8f25",
        "repo_type": "dataset",
        "local_path": "datasets/Design2Code",
        "purpose": "484 official held-out HTML/screenshot pairs plus rick.jpg",
    },
    {
        "id": "design2code-hf",
        "repo_id": "SALT-NLP/Design2Code-hf",
        "revision": "9d23e96b0b8dec04d5f5c7f0486f9a267ad81a8e",
        "repo_type": "dataset",
        "local_path": "datasets/Design2Code-hf",
        "purpose": "Official Parquet equivalent; its misleading train split is held-out evaluation, never training",
    },
    {
        "id": "image2struct-latex",
        "repo_id": "stanford-crfm/image2struct-latex-v1",
        "revision": "d889f4a4bed5d6394a5966e35f37686fae4070a2",
        "repo_type": "dataset",
        "local_path": "datasets/Image2Struct-latex",
        "purpose": "Complete official LaTeX release, including plot test and validation; case selection needs parity verification",
    },
    {
        "id": "cosyn-chemical",
        "repo_id": "allenai/CoSyn-400K",
        "revision": "86e46e1fd5e754d056169f0fb38f06c6997ff7de",
        "repo_type": "dataset",
        "local_path": "datasets/CoSyn-400K",
        "allow_patterns": [".gitattributes", "README.md", "chemical/*"],
        "purpose": "Complete chemical train/validation payload only; public validation is not yet proven to be paper ChemDraw test",
    },
]

# Object-store prefix of the verified mirrors (tricoder.io.storage).
MIRROR_ROOT = "tricoder/baseline_assets_20261007"


def safe_relative_path(name: str) -> Path:
    path = PurePosixPath(name)
    if not name or "\\" in name or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Unsafe asset path: {name!r}")
    if path.as_posix() != name or not path.parts:
        raise ValueError(f"Noncanonical asset path: {name!r}")
    if any(part.startswith(".") and part != ".gitattributes" for part in path.parts):
        raise ValueError(f"Private/cache asset path: {name!r}")
    return Path(*path.parts)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_payload_file(root: Path, record: dict[str, Any]) -> dict[str, Any]:
    relative = safe_relative_path(record["path"])
    candidate = root / relative
    for ancestor in [candidate, *candidate.parents]:
        if ancestor == root.parent:
            break
        if ancestor.is_symlink():
            raise ValueError(f"Symlink not allowed: {candidate}")
    if not candidate.is_file() or candidate.stat().st_size != record["size_bytes"]:
        raise ValueError(f"Missing/incomplete payload: {candidate}")
    digest = sha256_file(candidate)
    expected = record.get("upstream_lfs_sha256")
    if expected and digest != expected:
        raise ValueError(f"Upstream LFS checksum mismatch: {candidate}")
    if not expected:
        # Hugging Face reports a Git blob SHA-1 for non-LFS files. Verify the
        # byte-exact content including the Git blob header, not plain SHA-1.
        # Git SHA-1 is only the upstream blob protocol, not a security digest;
        # SHA-256 above remains the publication integrity digest.
        blob = hashlib.sha1(  # patternlint-disable-line poor-choice-of-hash-function
            usedforsecurity=False
        )  # patternlint-disable-line poor-choice-of-hash-function
        blob.update(f"blob {candidate.stat().st_size}\0".encode())
        with candidate.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                blob.update(chunk)
        if blob.hexdigest() != record["upstream_git_blob_sha1"]:
            raise ValueError(f"Upstream Git blob checksum mismatch: {candidate}")
    return {**record, "sha256": digest}


def metadata(asset: dict[str, Any]) -> dict[str, Any]:
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.repo_info(
        asset["repo_id"],
        repo_type=asset["repo_type"],
        revision=asset["revision"],
        files_metadata=True,
    )
    if info.sha != asset["revision"] or info.private or info.gated:
        raise ValueError(f"Revision/access mismatch for {asset['repo_id']}")
    records = []
    for entry in info.siblings:
        patterns = asset.get("allow_patterns")
        if patterns and not any(
            fnmatch.fnmatchcase(entry.rfilename, p) for p in patterns
        ):
            continue
        safe_relative_path(entry.rfilename)
        if entry.size is None or not entry.blob_id:
            raise ValueError(f"Missing upstream integrity metadata: {entry.rfilename}")
        records.append(
            {
                "path": entry.rfilename,
                "size_bytes": entry.size,
                "upstream_lfs_sha256": entry.lfs.sha256 if entry.lfs else None,
                "upstream_git_blob_sha1": entry.blob_id,
            }
        )
    if not records:
        raise ValueError(f"Empty asset selection: {asset['repo_id']}")
    return {
        **asset,
        "license_metadata": info.card_data.get("license") if info.card_data else None,
        "payload_files": sorted(records, key=lambda r: r["path"]),
    }


def run(command: list[str]) -> None:
    if command and command[0] == "store":
        from tricoder.io.storage import run_storage

        run_storage(command[1:])
        return
    subprocess.run(command, check=True)


def publish(root: Path, receipt: dict[str, Any]) -> dict[str, Any]:
    prefix = (
        f"{MIRROR_ROOT}/{receipt['repo_type']}s/{receipt['id']}/{receipt['revision']}"
    )
    # Stage only explicitly enumerated upstream payloads, never .git, caches,
    # credentials, derived records, or arbitrary files in the checkout.
    with tempfile.TemporaryDirectory(prefix="vincicoder-payload-") as staging:
        stage = Path(staging)
        for record in receipt["payload_files"]:
            relative = safe_relative_path(record["path"])
            target = stage / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / relative, target)
        inventory = stage / "_verified_inventory.json"
        inventory.write_text(json.dumps(receipt, indent=2) + "\n")
        run(["store", "mkdir", "-p", prefix])
        # putr --ignoreExisting handles existing files but not nested existing
        # directories. Upload each explicitly enumerated directory as a flat
        # batch, preserving no-overwrite behavior on resumed preparations.
        directories = sorted(
            {".", *(str(Path(r["path"]).parent) for r in receipt["payload_files"])}
        )
        for relative_directory in directories:
            with tempfile.TemporaryDirectory(
                prefix="vincicoder-flat-"
            ) as flat_directory:
                flat = Path(flat_directory)
                for record in receipt["payload_files"]:
                    relative = safe_relative_path(record["path"])
                    if str(relative.parent) == relative_directory:
                        shutil.copyfile(stage / relative, flat / relative.name)
                destination = prefix
                if relative_directory != ".":
                    destination += "/" + relative_directory
                else:
                    shutil.copyfile(inventory, flat / inventory.name)
                run(["store", "mkdir", "-p", destination])
                run(
                    [
                        "store",
                        "putr",
                        str(flat),
                        destination,
                        "--jobs",
                        "4",
                        "--ignoreExisting",
                    ]
                )
        # Download the complete mirror in one invocation; every file is checked
        # against the upstream-verified inventory, including preexisting files.
        with tempfile.TemporaryDirectory(prefix="vincicoder-readback-") as verify_dir:
            run(
                [
                    "store",
                    "getr",
                    prefix,
                    verify_dir,
                    "--jobs",
                    "4",
                    "--skip_root_dir",
                ]
            )
            for record in receipt["payload_files"]:
                downloaded = Path(verify_dir) / safe_relative_path(record["path"])
                if (
                    downloaded.stat().st_size != record["size_bytes"]
                    or sha256_file(downloaded) != record["sha256"]
                ):
                    raise ValueError(f"Store round-trip mismatch: {record['path']}")
            print(
                f"Readback verified {len(receipt['payload_files'])} payload files",
                flush=True,
            )
    completed = {
        **receipt,
        "status": "store_full_round_trip_verified",
        "store_uri": f"store://{prefix}/",
        "mirror_verification": "all upstream payload files downloaded back and SHA-256/size matched",
        "published_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return complete_publication(completed)


def complete_publication(completed: dict[str, Any]) -> dict[str, Any]:
    """Seal an already verified round trip; never replace an existing marker."""
    if completed.get("status") != "store_full_round_trip_verified":
        raise ValueError("Cannot seal an unverified publication")
    prefix = f"{MIRROR_ROOT}/{completed['repo_type']}s/{completed['id']}/{completed['revision']}"
    if completed.get("store_uri") != f"store://{prefix}/":
        raise ValueError("Publication destination identity mismatch")
    with tempfile.TemporaryDirectory(prefix="vincicoder-completion-") as directory:
        marker = Path(directory) / "_publication_complete.json"
        marker.write_text(json.dumps(completed, indent=2) + "\n")
        run(
            [
                "store",
                "put",
                str(marker),
                f"{prefix}/{marker.name}",
                "--ignoreExisting",
            ]
        )
        downloaded = Path(directory) / "verified-marker.json"
        run(["store", "get", f"{prefix}/{marker.name}", str(downloaded)])
        observed = json.loads(downloaded.read_text())
        identity_fields = [
            "id",
            "repo_type",
            "repo_id",
            "revision",
            "store_uri",
            "status",
            "payload_files",
        ]
        if any(observed.get(key) != completed.get(key) for key in identity_fields):
            raise ValueError("Publication marker identity/checksums mismatch")
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--action", choices=["download", "verify", "publish", "seal"], required=True
    )
    parser.add_argument("--asset", choices=[a["id"] for a in ASSETS], required=True)
    parser.add_argument(
        "--project-root", type=Path, default=Path(__file__).resolve().parent.parent
    )
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    asset = next(a for a in ASSETS if a["id"] == args.asset)
    root = args.project_root.resolve() / asset["local_path"]
    if args.action == "seal":
        # A migration for a previously completed/read-back mirror whose helper
        # predates completion markers. It does not confer verification on a
        # merely downloaded or uploaded asset.
        receipt = json.loads(args.receipt.read_text())
        if any(
            receipt.get(key) != asset[key]
            for key in ["id", "repo_id", "repo_type", "revision"]
        ):
            raise ValueError("Receipt does not match the pinned asset")
        receipt = complete_publication(receipt)
    elif args.action == "download":
        from huggingface_hub import snapshot_download

        receipt = metadata(asset)
        snapshot_download(
            asset["repo_id"],
            repo_type=asset["repo_type"],
            revision=asset["revision"],
            local_dir=root,
            allow_patterns=asset.get("allow_patterns"),
            max_workers=4,
        )
        receipt["status"] = "downloaded_not_yet_verified"
    else:
        receipt = metadata(asset)
        receipt["payload_files"] = [
            verify_payload_file(root, r) for r in receipt["payload_files"]
        ]
        receipt["status"] = "upstream_checksums_verified"
        receipt["file_count"] = len(receipt["payload_files"])
        receipt["size_bytes"] = sum(r["size_bytes"] for r in receipt["payload_files"])
        if args.action == "publish":
            receipt = publish(root, receipt)
            receipt["status"] = "store_full_round_trip_verified"
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in receipt.items() if k != "payload_files"}, indent=2
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
