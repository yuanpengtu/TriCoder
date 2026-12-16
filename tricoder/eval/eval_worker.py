# Portions adapted from HELM (crfm-helm 0.5.16, Copyright 2022 Stanford University, Apache License 2.0)
# and latex 0.7.0 (Copyright (c) 2015 Marc Brinkmann, BSD-3-Clause). See THIRD_PARTY_LICENSES.md.
"""Disposable, no-network benchmark-evaluation worker. Only run through sandbox.

program.txt is a JSON request {"mode": ..., ...}; the worker writes
result.json (the scorer report) and, when the program drew one, render.png.
A failing generated program is a scored failure, never a worker failure.
"""

import io
import json
import os
import re
import resource
import runpy
import shutil
import subprocess
import tempfile
import traceback
from pathlib import Path

# Same list as sandbox_render.ENVIRONMENT_MODULES: missing ones are infrastructure.
ENVIRONMENT_MODULES = (
    "PIL",
    "cairosvg",
    "indigo",
    "matplotlib",
    "mpl_toolkits",
    "numpy",
    "pandas",
    "playwright",
    "rdkit",
    "scipy",
    "seaborn",
    "squarify",
)


def python_exec(request: dict) -> dict:
    """Run one generated Python program; Exec means it finished without error."""
    Path("program.py").write_text(request["code"])
    before = set(Path(".").iterdir())
    try:
        runpy.run_path("program.py", run_name="__main__")
        error = None
    except BaseException as caught:  # noqa: B036 -- SystemExit too is a failed program
        # A missing package is named undotted; a missing submodule of an
        # installed one (mpl_toolkits.basemap) is the program's own failure.
        if isinstance(caught, ModuleNotFoundError) and (
            caught.name in ENVIRONMENT_MODULES
        ):
            raise  # the supervisor stops on a missing environment module
        if isinstance(caught, SystemExit) and caught.code in (None, 0):
            error = None
        else:
            error = "".join(traceback.format_exception_only(type(caught), caught))[
                -400:
            ]
    images = sorted(
        path
        for path in set(Path(".").iterdir()) - before
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"} and path.is_file()
    )
    from PIL import Image

    for path in images:
        try:
            with Image.open(path) as image:
                image.convert("RGB").save("render.png")
            break
        except (OSError, ValueError):  # an unreadable file is the program's failure
            continue
    return {"executed": error is None, "error": error, "images": len(images)}


# helm_latex: HELM's image2latex compiler, ported verbatim from crfm-helm 0.5.16
# (Apache-2.0) scenarios/vision_language/image2struct/utils_latex.py (hlog and
# the per-message example comments dropped) plus the latex 0.7.0 (BSD-3-Clause)
# build.py/exc.py code that its build_pdf call runs. build_pdf returns bytes.

# LaTeX preamble
# Make sure to install "latex-full".
TEX_INCLUDES = r"""
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{xcolor}
\usepackage{algorithm}
\usepackage{algorithmicx}
\usepackage{algpseudocode}
\usepackage{listings}
\usepackage{stfloats}
\usepackage{epstopdf}
\usepackage{pgfplots}
\usepackage{tikz}
\usepackage{tikz-cd}
\usepackage{tikz-qtree}
\usepackage{tikz-dependency}
\usepackage{tikz-3dplot}
\usepackage{tikz-network}
\usepackage[flushleft]{threeparttable}
\usepackage{adjustbox}
"""

# LaTeX delimiters
TEX_BEGIN_FILE = r"""\documentclass{article}"""
TEX_BEGIN_DOCUMENT = r"""\begin{document}"""
TEX_END_DOCUMENT = r"""\end{document}"""

# Number of times to try to fix the LaTeX code
MAX_NUM_TRIES = 3

TEX_REPLACE_NUMBERING = [
    ("{equation}", "{equation*}"),
    ("{align}", "{align*}"),
    ("{alignat}", "{alignat*}"),
    ("{gather}", "{gather*}"),
    ("{flalign}", "{flalign*}"),
    ("{multline}", "{multline*}"),
    ("{eqnarray}", "{eqnarray*}"),
    ("{subeqnarray}", "{subeqnarray*}"),
    ("{multline}", "{multline*}"),
    ("{aligneq}", "{aligneq*}"),
]


class OptionalDependencyNotInstalled(Exception):
    pass


class LatexBuildError(Exception):
    """latex 0.7.0 exc.LatexBuildError: str() is the whole pdflatex log."""

    def __init__(self, logfn=None):
        if os.path.exists(logfn):
            binlog = open(logfn, "rb").read()
            self.log = binlog.decode("latin1", "ignore")
        else:
            self.log = None

    def __str__(self):
        return str(self.log)


def build_pdf(source, texinputs=[]):  # noqa: B006 -- upstream signature
    """latex 0.7.0 build_pdf: its preferred LatexMkBuilder when latexmk is on
    PATH (texlive-full), else PdfLatexBuilder (rerun until the .aux settles)."""
    latex_cmd = [
        "pdflatex",
        "-interaction=batchmode",
        "-halt-on-error",
        "-no-shell-escape",
        "-file-line-error",
    ]
    latexmk = shutil.which("latexmk") and shutil.which("pdflatex")
    if not latexmk and not shutil.which("pdflatex"):
        raise RuntimeError(
            "No available builder could be instantiated. "
            "Please make sure LaTeX is installed."
        )
    with tempfile.TemporaryDirectory() as tmpdir:
        with tempfile.NamedTemporaryFile(
            suffix=".latex", prefix="tmp", dir=tmpdir, delete=False
        ) as tmp:
            tmp.write(source.encode("utf8"))
        base_fn = os.path.splitext(tmp.name)[0]
        output_fn = base_fn + ".pdf"
        newenv = os.environ.copy()
        newenv["TEXINPUTS"] = os.pathsep.join(texinputs) + os.pathsep
        if latexmk:
            args = [
                "latexmk",
                "-pdf",
                "-pdflatex={}".format(" ".join(latex_cmd + ["%O", "%S"])),
                tmp.name,
            ]
            try:
                subprocess.check_call(
                    args,
                    cwd=tmpdir,
                    env=newenv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except subprocess.CalledProcessError as e:
                raise LatexBuildError(base_fn + ".log") from e
        else:
            prev_aux = None
            runs_left = 15
            while runs_left:
                try:
                    subprocess.check_call(
                        latex_cmd + [tmp.name],
                        cwd=tmpdir,
                        env=newenv,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                    )
                except subprocess.CalledProcessError as e:
                    raise LatexBuildError(base_fn + ".log") from e
                aux = open(base_fn + ".aux", "rb").read()
                if aux == prev_aux:
                    break
                prev_aux = aux
                runs_left -= 1
            else:
                raise RuntimeError(
                    "Maximum number of runs (15) without a stable .aux file reached."
                )
        return open(output_fn, "rb").read()


def latex_to_pdf(latex_code, assets_path):
    # Compiling LaTeX code to PDF
    path = os.path.join(os.path.abspath(os.path.dirname(__file__)), assets_path)
    pdf = build_pdf(latex_code, texinputs=[path, ""])
    return io.BytesIO(pdf)  # Convert PDF to a byte stream


def pdf_to_image(pdf_stream, crop=False, resize_to=None):
    from pdf2image import convert_from_bytes
    from PIL import ImageOps

    # Convert the first page of the PDF stream to an image
    images = convert_from_bytes(pdf_stream.read(), first_page=1, last_page=1)
    if images:
        image = images[0]

        # Removes the white border around the image
        if crop:
            (w, h) = image.size
            image = image.crop((0, 0, w, h - int(h * 0.2)))  # Remove pagination
            image = image.crop(ImageOps.invert(image).getbbox())  # Remove white border

        # Resize the image
        if resize_to:
            image = image.resize(resize_to)

        return image
    else:
        raise Exception("PDF to Image conversion failed")


def handle_latex_error(
    e, original_latex_code, assets_path, crop, resize_to, num_try_remaining
):
    # Check for error that are caused by the original LaTeX code itself
    # and should not be fixed by trying again with a different code
    str_e = str(e).replace("\n", "")
    for error_message in [
        r"""Undefined control sequence""",
        r"""LaTeX Error: Lonely \item--perhaps a missing list environment.""",
        r"""Missing } inserted""",
        r"""Missing { inserted""",
        r"""Double subscript.""",
        r"""LaTeX Error: Not in outer par mode.""",
        r"""Extra alignment tab has been changed to \cr.""",
        "Missing \\",
        r"""LaTeX Error: \begin{""",
        r"""Misplaced \noalign""",
        r""" already defined.""",
    ]:
        if error_message in str_e:
            raise RuntimeError(str(e)) from e

    if num_try_remaining > 0:
        # Check if the error is easily fixable
        fixed_code = original_latex_code

        # Equation not in math mode
        # Error format: "Missing $ inserted" or "<command> allowed only in math mode"
        if "Missing $ inserted" in str(e) or " allowed only in math mode" in str_e:
            # Only wrap the content after \begin{document} and before \end{document}
            fixed_code = re.sub(
                r"(?<=\\begin{document})(.*?)(?=\\end{document})",
                r"$$\1$$",
                fixed_code,
                flags=re.DOTALL,
            )  # Use \begin{equation} instead of $ to avoid inline mode

        # Missing include
        # Error format: "LaTeX Error: Environment <env> undefined."
        undefined_search = re.search(r"LaTeX Error: Environment (.*) undefined", str_e)
        if undefined_search:
            assert TEX_INCLUDES in fixed_code, (
                f"TEX_INCLUDES should be present in the code. code={fixed_code}"
            )
            # Since we cannot know the name of the package that contains the missing environment,
            # we simply hope that they are named the same way.
            env_undefined = undefined_search.group(1)

            if f"\\usepackage{{{env_undefined}}}" in fixed_code:
                # We already tried to include the missing package, but it probably
                # does not exist, so we raise an error
                raise RuntimeError(str(e)) from e

            fixed_code = fixed_code.replace(
                TEX_BEGIN_FILE, TEX_BEGIN_FILE + f"\n\\usepackage{{{env_undefined}}}\n"
            )

        # Try again with the fixed code (if the fixed code is different from the original code)
        if fixed_code != original_latex_code:
            return latex_to_image(
                fixed_code,
                assets_path=assets_path,
                crop=crop,
                resize_to=resize_to,
                num_try_remaining=num_try_remaining - 1,
            )

    raise RuntimeError(str(e)) from e


def latex_to_image(
    original_latex_code,
    assets_path,
    crop=False,
    resize_to=None,
    num_try_remaining=MAX_NUM_TRIES,
):
    # 0. Remove all environments that might cause numbering
    # This is important because the numbering of the equations might change
    # the bounding box of the image.
    for replace in TEX_REPLACE_NUMBERING:
        original_latex_code = original_latex_code.replace(replace[0], replace[1])
    # Also removes all \label commands
    # If it is followed by a \n, it should be removed as well
    original_latex_code = re.sub(r"\\label\{.*?\}[\t ]*(\n)?", "", original_latex_code)

    # 1. Add begin/end document if not present
    if (
        TEX_BEGIN_DOCUMENT not in original_latex_code
        and TEX_BEGIN_FILE not in original_latex_code
    ):
        original_latex_code = TEX_BEGIN_DOCUMENT + original_latex_code
    if TEX_END_DOCUMENT not in original_latex_code:
        original_latex_code = original_latex_code + TEX_END_DOCUMENT

    # 2. Add preamble
    # 2.1. Remove \documentclass if present to make sure we use our own
    documentclass_search = re.search(
        r"\\documentclass(\[.*?\])?\{.*?\}", original_latex_code
    )
    documentstyle_search = re.search(
        r"\\documentstyle(\[.*?\])?\{.*?\}", original_latex_code
    )
    if documentclass_search:
        matching_string = documentclass_search.group()
        original_latex_code = original_latex_code.replace(
            matching_string, TEX_BEGIN_FILE
        )
    elif documentstyle_search:
        matching_string = documentstyle_search.group()
        original_latex_code = original_latex_code.replace(
            matching_string, TEX_BEGIN_FILE
        )
    else:
        # If there is no \documentclass, we add our own
        original_latex_code = TEX_BEGIN_FILE + "\n\n" + original_latex_code

    # 2.2. Add includes. In this ste we remove all includes for the default ones.
    original_latex_code = re.sub(
        r"\\usepackage(\[.*?\])?\{.*\}", "", original_latex_code
    )
    original_latex_code = original_latex_code.replace(
        TEX_BEGIN_FILE, TEX_BEGIN_FILE + "\n" + TEX_INCLUDES + "\n"
    )

    latex_code = original_latex_code
    try:
        pdf_stream = latex_to_pdf(latex_code, assets_path=assets_path)
        image = pdf_to_image(pdf_stream, crop=crop, resize_to=resize_to)
        return image, {"image_size": image.size, "latex_code": latex_code}
    except RuntimeError as e:
        if (
            str(e)
            == "No available builder could be instantiated. Please make sure LaTeX is installed."
        ):
            raise OptionalDependencyNotInstalled(
                "Optional dependency LaTeX is not installed. "
                "Please install LaTeX and make sure it is available in your PATH."
                "You can install LaTeX on Ubuntu with `sudo apt-get install texlive-full`."
            ) from e
        else:
            return handle_latex_error(
                e, original_latex_code, assets_path, crop, resize_to, num_try_remaining
            )
    except Exception as e:
        return handle_latex_error(
            e, original_latex_code, assets_path, crop, resize_to, num_try_remaining
        )


def first_latex_error(message: str) -> str:
    """First `! error` or `file:line: error` log line, plus context."""
    lines = message.splitlines()
    for number, line in enumerate(lines):
        if re.match(r"! |([a-zA-Z]:)?[^:]+:[0-9]+:", line):
            return "\n".join(lines[number : number + 3])
    return message[-400:]


def helm_latex(request: dict) -> dict:
    """HELM LatexCompilerAnnotator after its delimiter stripping (done by the
    adapter): any failure scores 0, but a broken TeX runtime is reported."""
    try:
        import pdf2image  # noqa: F401
    except ImportError:
        return {"compiled": False, "environment_error": "pdf2image is missing"}
    missing = [x for x in ("pdflatex", "pdfinfo", "pdftoppm") if not shutil.which(x)]
    if missing:
        return {"compiled": False, "environment_error": "missing " + " ".join(missing)}
    try:
        image, _ = latex_to_image(request["code"], "", crop=True)
    except Exception as caught:  # HELM: CompilationError and unknown errors score 0
        report = {"compiled": False, "error": first_latex_error(str(caught))}
        if "not found" in str(caught):
            try:  # texlive-full compiles HELM's fixed preamble; this runtime must too
                latex_to_pdf(
                    TEX_BEGIN_FILE
                    + TEX_INCLUDES
                    + TEX_BEGIN_DOCUMENT
                    + "x"
                    + TEX_END_DOCUMENT,
                    "",
                )
            except Exception as broken:  # noqa: B902
                report["environment_error"] = first_latex_error(str(broken))
        return report
    if image.width * image.height > 83_000_000:  # sandbox_render.MAX_PIXELS
        return {"compiled": False, "error": "render exceeds the sandbox pixel limit"}
    image.save("render.png")
    return {"compiled": True, "size": list(image.size)}


MODES = {"python_exec": python_exec, "helm_latex": helm_latex}


def main() -> None:
    if os.environ.get("VINCICODER_SANDBOX") != "1" or Path.cwd() != Path("/job"):
        raise RuntimeError("evaluation worker requires the isolated /job sandbox")
    resource.setrlimit(resource.RLIMIT_CPU, (25, 25))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3, 8 * 1024**3))
    request = json.loads(Path("program.txt").read_text())
    report = MODES[request["mode"]](request)
    Path("result.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
