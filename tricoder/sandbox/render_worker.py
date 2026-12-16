"""Disposable, no-network ViRL rendering worker. Only run through the sandbox."""

import argparse
import os
import re
import resource
import runpy
import subprocess
from pathlib import Path


def main() -> None:
    if os.environ.get("VINCICODER_SANDBOX") != "1" or Path.cwd() != Path("/job"):
        raise RuntimeError("renderer requires the isolated /job sandbox")
    resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024**2, 32 * 1024**2))
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    parser = argparse.ArgumentParser()
    parser.add_argument("language", choices=["python", "svg", "html", "latex"])
    args = parser.parse_args()
    # Chromium reserves large virtual address ranges. Physical memory and the
    # entire descendant PID tree are bounded by the parent cgroup, not RLIMIT_AS.
    if args.language != "html":
        resource.setrlimit(resource.RLIMIT_AS, (8 * 1024**3, 8 * 1024**3))
    code = Path("program.txt").read_text()
    if args.language == "svg":
        import cairosvg

        cairosvg.svg2png(
            bytestring=code.encode(),
            write_to="render.png",
            output_width=336,
            output_height=336,
            background_color="white",
        )
    elif args.language == "python":
        # Preserve upstream supported save/show substitutions, but inside isolation.
        for prefix in ["fig.write_image", "fig.savefig", "plt.savefig"]:
            if prefix in code:
                code = re.sub(
                    re.escape(prefix) + r"\s*\((['\"].*?['\"]|[a-zA-Z0-9_]+)",
                    prefix + "('render.png'",
                    code,
                )
                break
        if "plt.show()" in code:
            code = code.replace("plt.show()", "plt.savefig('render.png')")
        elif "fig.show()" in code:
            code = code.replace("fig.show()", "fig.savefig('render.png')")
        elif "rdkit" in code:
            code = re.sub(
                r"(drawer\.WriteDrawingText\s*\()(.*?)(\))", r"\1'render.png'\3", code
            )
        elif "indigo" in code:
            code = re.sub(
                r"(renderer\.renderToFile\s*\(\s*[^,]+,\s*)(.*?)(\))",
                r"\1'render.png'\3",
                code,
            )
        elif "render.png" not in code:
            code += "\nimport matplotlib.pyplot as plt\nplt.savefig('render.png')\n"
        Path("program.py").write_text(code)
        runpy.run_path("program.py", run_name="__main__")
    elif args.language == "html":
        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            native_browser = (
                Path(os.environ.get("PLAYWRIGHT_BROWSERS_PATH", "/browsers"))
                / "chromium-1187/chrome-linux/chrome"
            )
            sandbox_browser = os.environ.get("VINCICODER_CHROMIUM_EXECUTABLE")
            if sandbox_browser:
                if (
                    sandbox_browser != "/usr/bin/chromium-browser"
                    or not Path(sandbox_browser).is_file()
                ):
                    raise RuntimeError("sandbox Chromium runtime missing")
                native_browser = Path(sandbox_browser)
            browser = playwright.chromium.launch(
                executable_path=str(native_browser)
                if native_browser.is_file()
                else None,
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage"],
            )
            page = browser.new_page()
            page.route("**/*", lambda route: route.abort())
            page.set_content(code, wait_until="load", timeout=6000)
            page.screenshot(
                path="render.png", full_page=True, animations="disabled", timeout=6000
            )
            browser.close()
    else:
        if "\\documentclass" not in code:
            code = (
                "\\documentclass[preview,border=3.14mm]{standalone}\n"
                "\\usepackage{amsmath,amssymb,graphicx,xcolor,tikz,pgfplots}\n"
                "\\pgfplotsset{compat=1.17}\n\\begin{document}\n"
                + code
                + "\n\\end{document}"
            )
        code = re.sub(
            r"\\documentclass(\[.*?\])?\s*\{article\}",
            lambda _: "\\documentclass[tikz,border=3.14mm]{standalone}",
            code,
            count=1,
        )
        Path("document.tex").write_text(code)
        subprocess.run(
            [
                "pdflatex",
                "-no-shell-escape",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "document.tex",
            ],
            check=True,
            timeout=10,
        )
        from pdf2image import convert_from_path

        convert_from_path(
            "document.pdf", dpi=300, first_page=1, last_page=1, timeout=10
        )[0].save("render.png")
    if not Path("render.png").is_file():
        raise ValueError("renderer produced no image")


if __name__ == "__main__":
    main()
