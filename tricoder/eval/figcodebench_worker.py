# Portions adapted from FigCodeBench (github.com/zijianchen98/FigCodeBench, rev 89f78161),
# Copyright (c) 2026 Zijian Chen, MIT License. See THIRD_PARTY_LICENSES.md.
"""FigCodeBench sandbox worker: runs one program as the official figure_generation/
scripts do (github.com/zijianchen98/FigCodeBench@89f78161), in the sandbox.

python (generating_python.py): plt.show()/plt.savefig() calls removed, Agg
prepended, savefig(dpi=300, bbox_inches="tight", facecolor="white") appended.
latex (generating_latex.py): xelatex -interaction=nonstopmode, one pass, 120 s;
page 1 at 300 dpi with pdftoppm (what pdf2image runs).
R (generating_R.py): png(8 x 6 in, res 300); source(print.eval=TRUE); dev.off().
Success = exit 0 and the PNG exists. Missing packages are not installed (no
network in sandbox); the runtimes carry what the reference programs use.
"""

from __future__ import annotations  # the sandbox VM runs it on Python 3.9

import json
import os
import re
import subprocess
import sys
from pathlib import Path

TIMEOUT = 55  # the official 60 s, inside the sandbox unit's limit
# A program gets under 2 GB in a sandbox VM and a render returns at most 32 MB:
# a figure above 16 MP at 300 dpi renders at the dpi that fits (a vector
# figure scaled down; scores use 256x256), then is scaled until it fits.
MAX_PIXELS, MAX_BYTES = 16_000_000, 30 * 1024**2
SAVE = """

# figure_generation/: savefig(dpi=300, bbox_inches='tight', facecolor='white').
import io as _fcb_io
from PIL import Image as _FcbImage
_fcb_buffer = _fcb_io.BytesIO()
_fcb_width, _fcb_height = plt.gcf().get_size_inches()
_fcb_dpi = min(300.0, ({max_pixels} / max(_fcb_width * _fcb_height, 1e-6)) ** 0.5)
plt.savefig(_fcb_buffer, format='png', dpi=_fcb_dpi, bbox_inches='tight', facecolor='white', transparent=False)
plt.close('all')
_FcbImage.MAX_IMAGE_PIXELS = None
_fcb_image = _FcbImage.open(_fcb_buffer)
_fcb_pixels = _fcb_image.width * _fcb_image.height
while _fcb_pixels > {max_pixels} or _fcb_buffer.getbuffer().nbytes > {max_bytes}:
    _fcb_scale = min(0.7, ({max_pixels} / _fcb_pixels) ** 0.5)
    _fcb_image = _fcb_image.convert('RGB').resize((int(_fcb_image.width * _fcb_scale), int(_fcb_image.height * _fcb_scale)), _FcbImage.Resampling.LANCZOS)
    _fcb_pixels = _fcb_image.width * _fcb_image.height
    _fcb_buffer = _fcb_io.BytesIO()
    _fcb_image.save(_fcb_buffer, format='png')
open({output!r}, 'wb').write(_fcb_buffer.getvalue())
"""


def python(code: str) -> dict:
    code = re.sub(r"plt\.show\s*\(.*?\)", "", code)
    code = re.sub(r"plt\.savefig\s*\(.*?\)", "", code)
    output = Path("render.png").resolve().as_posix()
    Path("program.py").write_text(
        "import matplotlib\nmatplotlib.use('Agg')\nimport matplotlib.pyplot as plt\n\n"
        + code
        + SAVE.format(output=output, max_pixels=MAX_PIXELS, max_bytes=MAX_BYTES)
    )
    try:
        done = subprocess.run(
            [sys.executable, "program.py"],
            capture_output=True,
            text=True,
            timeout=TIMEOUT,
        )
        error = None if done.returncode == 0 else done.stderr[-800:] or "exit status"
    except subprocess.TimeoutExpired:
        error = f"timeout after {TIMEOUT} s"
    if error is None and not Path("render.png").is_file():
        error = "ran without error but generated no image"
    if error is not None:
        Path("render.png").unlink(missing_ok=True)  # a failed run renders nothing
    return {"executed": error is None, "error": error}


TEX, POPPLER, R_HOME = Path("/tex/texlive"), Path("/tex/usr"), Path("/tex/r")
LATEX_TIMEOUT = 120  # generating_latex.py; the sandbox unit allows rasterizing after


def fit(path: Path) -> None:
    """Scale a render down until sandbox returns it (pixel and byte limits)."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as image:
        image.load()
    while image.width * image.height > MAX_PIXELS or path.stat().st_size > MAX_BYTES:
        scale = min(0.7, (MAX_PIXELS / (image.width * image.height)) ** 0.5)
        image = image.convert("RGB").resize(
            (int(image.width * scale), int(image.height * scale)),
            Image.Resampling.LANCZOS,
        )
        image.save(path)


def run(command: list, timeout: int, env: dict, log: str) -> str | None:
    """None on exit 0, else the error a failed program reports."""
    try:
        done = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return f"timeout after {timeout} s"
    if done.returncode == 0:
        return None
    text = done.stdout if log == "stdout" else done.stderr
    # xelatex runs on after its first error ("! ..."), so that line can sit far
    # above the tail: keep it, with its context, before the tail.
    first = text.find("\n! ")
    keep = 0 <= first < len(text) - 800
    head = text[first + 1 : first + 400] + "\n[...]\n" if keep else ""
    return (head + text[-800:]) or "exit status"


def latex(code: str) -> dict:
    Path("program.tex").write_text(code, encoding="utf-8")
    Path("latex").mkdir()
    env = {
        "PATH": f"{TEX}/bin/x86_64-linux:/usr/bin:/bin",
        "HOME": "/job",
        "TEXMFVAR": "/job/texmf-var",
        "LANG": "C.UTF-8",
        "FONTCONFIG_FILE": f"{TEX}/fonts.conf",
        "LD_LIBRARY_PATH": f"{TEX}/lib",
    }
    command = [
        "xelatex",
        "-interaction=nonstopmode",
        "-output-directory=latex",
        "program.tex",
    ]
    error = run(command, LATEX_TIMEOUT, env, "stdout")
    pdf = Path("latex/program.pdf")
    if error is None and not pdf.is_file():
        error = "compiled without error but produced no PDF"
    if error is None:
        command = [
            f"{POPPLER}/bin/pdftoppm",
            "-r",
            "300",
            "-f",
            "1",
            "-l",
            "1",
            "-png",
            "-singlefile",
            str(pdf),
            "render",
        ]
        error = run(command, 25, {"LD_LIBRARY_PATH": f"{POPPLER}/lib64"}, "stderr")
    if error is None and not Path("render.png").is_file():
        error = "no page rendered"
    if error is not None:
        Path("render.png").unlink(missing_ok=True)
        return {"executed": False, "error": error}
    fit(Path("render.png"))
    return {"executed": True, "error": None}


# R_display (not official): the program's own saving draws on the evaluated
# device instead, as generating_python.py strips plt.savefig(): ggsave() prints
# its plot (size arguments ignored) and file devices / dev.off() are no-ops.
DISPLAY = (
    "ggsave <- function(filename = NULL, plot = ggplot2::last_plot(), ...) {"
    " if (inherits(plot, 'ggplot')) print(plot)"
    " else { grid::grid.newpage(); grid::grid.draw(plot) }; invisible(filename) }; "
    "for (.f in c('png', 'jpeg', 'bmp', 'tiff', 'pdf', 'svg', 'cairo_pdf',"
    " 'dev.off', 'graphics.off', 'dev.new')) assign(.f, function(...) invisible(NULL)); "
)


def r(code: str, display: bool = False) -> dict:
    Path("program.R").write_text(code, encoding="utf-8")
    output = Path("render.png").resolve().as_posix()
    device = f"png('{output}', width=8, height=6, units='in', res=300); "
    expression = (
        f"grDevices::{device}{DISPLAY}source('program.R', print.eval=TRUE); "
        "grDevices::dev.off()"
        if display
        else f"{device}source('program.R', print.eval=TRUE); dev.off()"
    )
    env = {
        "PATH": f"{R_HOME}/bin:/usr/bin:/bin",
        "HOME": "/job",
        "LANG": "C.UTF-8",
        "TMPDIR": "/job",
        "OMP_NUM_THREADS": "1",  # as the sandbox sets for Python programs
        "OPENBLAS_NUM_THREADS": "1",
    }
    error = run([f"{R_HOME}/bin/Rscript", "-e", expression], TIMEOUT, env, "stderr")
    if error is None and not Path("render.png").is_file():
        error = "ran without error but generated no image"
    if error is not None:
        Path("render.png").unlink(missing_ok=True)
        return {"executed": False, "error": error}
    fit(Path("render.png"))
    return {"executed": True, "error": None}


MODES = {
    "python": python,
    "latex": latex,
    "R": r,
    "R_display": lambda code: r(code, display=True),
}


def main() -> None:
    if os.environ.get("VINCICODER_SANDBOX") != "1" or Path.cwd() != Path("/job"):
        raise RuntimeError("FigCodeBench worker requires the isolated /job sandbox")
    request = json.loads(Path("program.txt").read_text())
    report = MODES[request["mode"]](request["code"])
    Path("result.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
