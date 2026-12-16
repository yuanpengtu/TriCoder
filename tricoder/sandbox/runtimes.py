"""Pinned sandbox runtime archives for the 2D/plot RL reward renderer.

Each archive is a tar.gz of read-only `tex/` and/or `python/` trees that the
sandbox wrapper (tricoder.sandbox.service.vm_wrapper) bind-mounts into the
renderer unit. Archives are addressed in the object store (tricoder.io.storage)
and verified by SHA-256 before use. The archives themselves are not part of
this code release (see README, "Known gaps").
"""

BASE = "store://tricoder/"
# LaTeX route: the TL2020 base minus doc/ and Playwright plus 97 missing TL2020
# packages (composed offline; builder not included); kept members byte-identical,
# img2tex references rendering 7,425 -> 9,090 of 10k, Image2Struct 0 -> 295/300.
SANDBOX_URI = BASE + "sandbox_runtime_x86_latex_v2_20261010T0634/runtime.tar.gz"
SANDBOX_SHA = "e838e2e84009227c41a14fc9f37358384f3a49e7dc26f3004944bec4d354dee2"
# Every language but LaTeX: the RDKit/Indigo runtime (no TeX) plus squarify 0.4.4.
SANDBOX_PYTHON_URI = BASE + "sandbox_runtime_x86_python_squarify_20261009T1636/runtime.tar.gz"
SANDBOX_PYTHON_SHA = "0fdae943654d76d32596a0849196549942a76cc30e744613f1cb23a95ea33ee7"
# Byte-identical member subsets of SANDBOX_PYTHON (pixel-identical renders, 3-4x
# faster): Playwright only for HTML, squarify only for non-chemistry Python.
SANDBOX_BROWSER_URI = BASE + "sandbox_runtime_x86_browser_20261009T2045/runtime.tar.gz"
SANDBOX_BROWSER_SHA = "c783e7d36f989f1466ce280d9f626323c625a11a322299ffe7e08f101c7ab7f5"
SANDBOX_PYPLOT_URI = BASE + "sandbox_runtime_x86_pyplot_20261009T2045/runtime.tar.gz"
SANDBOX_PYPLOT_SHA = "f40b713c470c63c70aaa2798e1afc56d74502e35a4626b0e1250d51fad1d3a24"
