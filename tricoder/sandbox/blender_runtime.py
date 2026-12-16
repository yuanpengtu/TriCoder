#!/usr/bin/env python3
"""Trim the official Blender 5.0.1 Linux build into a sandbox squashfs runtime.

3DCodeBench executes and renders with Blender 5.0 (Cycles, CPU in sandbox). The
official tarball (SHA-256 checked against the release .sha256 on two mirrors)
is 374 MB xz / 1.2 GB unpacked. A sandbox VM has 2 GB RAM and its working
directory is a 1 GB tmpfs, so the runtime ships as a read-only squashfs
image that the root supervisor loop-mounts: only the compressed image costs
memory, nothing is extracted. Only files Blender never loads in a headless
CPU render are dropped: GPU-only kernels and denoiser devices, the bundled
software-GL Mesa (the sandbox CentOS 9 image has system X11/GL), translations,
Python's static library, build tooling and Python bindings no geometry script
needs (USD pxr, MaterialX, OpenVDB, OpenImageIO). The packages the reference
scripts import beyond Blender's Python (scipy, trimesh, shapely, scikit-image;
hash-pinned in requirements-blender-sandbox.txt) are added to its site-packages.
Kept files are
byte-identical; the image is deterministic (sorted, root-owned, time 0) with
everything under `blender/`, symlinks included.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

SOURCE_SHA256 = "8019580ee1b7262e505f4196a00237ccf743c88d205b38d34201510676e60b09"
ROOT = "blender-5.0.1-linux-x64/"
SITE = "5.0/python/lib/python3.11/site-packages/"
DROP = (
    # The oneAPI kernel library, libsycl and its loader are linked by the
    # blender binary itself and stay; their device adapters are dlopen()ed.
    "lib/libhiprt64.so",
    "lib/libur_adapter_",
    "lib/libOpenImageDenoise_device_cuda",
    "lib/libOpenImageDenoise_device_hip",
    "lib/libOpenImageDenoise_device_sycl",
    "lib/mesa/",
    "5.0/datafiles/locale/",
    "5.0/python/lib/libpython3.11.a",
    "5.0/python/lib/python3.11/config-3.11-x86_64-linux-gnu/",
    SITE + "Cython",
    SITE + "cython.py",
    SITE + "pip/",
    SITE + "pip-",
    SITE + "pxr/",
    SITE + "MaterialX/",
    SITE + "openvdb.",
    SITE + "OpenImageIO/",
    SITE + "setuptools",
    "5.0/python/lib/python3.11/ensurepip/",
    "blender-thumbnailer",
    "blender-softwaregl",
)
# Libraries the sandbox image provides (verified present there); everything else a
# kept binary links must be bundled.
SYSTEM = {"libGL.so.1"}
MKSQUASHFS = (
    "mksquashfs",
    "-noappend",
    "-all-root",
    "-no-xattrs",
    "-mkfs-time",
    "0",
    "-all-time",
    "0",
    "-comp",
    "xz",
    "-Xbcj",
    "x86",
    "-b",
    "1M",
    "-processors",
    "1",
    "-quiet",
)


def kept(name: str) -> str | None:
    """`blender/<relative>` for a kept member, else None."""
    if not name.startswith(ROOT):
        raise ValueError("unexpected member outside the release root: " + name)
    relative = name[len(ROOT) :]
    if not relative or relative.startswith(DROP):
        return None
    return "blender/" + relative


def check_linked_libraries(tree: Path, released: set[str]) -> None:
    """Every bundled library a kept binary links (DT_NEEDED) is kept too."""
    present = {path.name for path in (tree / "blender/lib").rglob("*")}
    for path in [tree / "blender/blender", *(tree / "blender/lib").rglob("*")]:
        if path.is_symlink() or not path.is_file():
            continue
        if path.read_bytes()[:4] != b"\x7fELF":
            continue
        dynamic = subprocess.run(
            ["readelf", "-d", str(path)], capture_output=True, text=True, check=True
        ).stdout
        for needed in re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", dynamic):
            if needed in released and needed not in present and needed not in SYSTEM:
                raise ValueError(f"{path.name} links dropped library {needed}")


def build(source: Path, output: Path, extra: Path) -> dict:
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Blender release archive differs from its pin")
    files = symlinks = size = 0
    released = set()
    with tempfile.TemporaryDirectory() as temporary:
        tree = Path(temporary) / "tree"
        with tarfile.open(source, "r:xz") as release:
            for member in release:
                if member.isdir():
                    continue
                if member.name.startswith(ROOT + "lib/"):
                    released.add(member.name.rsplit("/", 1)[1])
                name = kept(member.name)
                if name is None:
                    continue
                target = tree / name
                target.parent.mkdir(parents=True, exist_ok=True)
                if member.issym():
                    if "/" in member.linkname or member.linkname in ("", ".", ".."):
                        raise ValueError("symlink leaves its directory: " + member.name)
                    os.symlink(member.linkname, target)
                    symlinks += 1
                elif member.isfile():
                    with release.extractfile(member) as data, target.open("xb") as out:
                        shutil.copyfileobj(data, out)
                    target.chmod(0o755 if member.mode & 0o111 else 0o644)
                    files, size = files + 1, size + member.size
                else:
                    raise ValueError("unsupported member type: " + member.name)
        for link in tree.rglob("*"):
            if link.is_symlink() and not link.resolve().is_file():
                raise ValueError("symlink target was dropped: " + str(link))
        check_linked_libraries(tree, released)
        site = tree / "blender" / SITE
        for path in sorted(extra.iterdir()):
            if path.name == "bin":  # console scripts for the installing host
                continue
            if (site / path.name).exists():
                raise ValueError("extra package shadows a Blender one: " + path.name)
            if path.is_dir():
                shutil.copytree(path, site / path.name, symlinks=False)
            else:
                shutil.copy2(path, site / path.name)
        subprocess.run(
            [*MKSQUASHFS[:1], str(tree), str(output), *MKSQUASHFS[1:]], check=True
        )
    return {
        "source_sha256": SOURCE_SHA256,
        "image_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "image_bytes": output.stat().st_size,
        "files": files,
        "symlinks": symlinks,
        "file_bytes": size,
        "dropped_prefixes": list(DROP),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--extra-site-packages",
        type=Path,
        required=True,
        help="uv pip install --target output of requirements-blender-sandbox.txt",
    )
    args = parser.parse_args()
    print(
        json.dumps(build(args.source, args.output, args.extra_site_packages), indent=1),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
