"""Disposable, no-network Design2Code screenshot worker. Only run through sandbox.

program.txt is {"pages": base64(zlib(JSON [html, html_p, html_p_1])), "rick":
base64 rick.jpg}: one page and its two colour-perturbed variants, built by
design2code.py. Each is screenshotted with Design2Code's protocol, from a
file:// URL beside rick.jpg; a page
that fails is the official blank 1280x960 white screenshot. render.png stacks
the three screenshots top to bottom (lossless) and result.json gives their
sizes, so block extraction and the metrics run outside sandbox. A driver or browser
that cannot start is an environment defect (exit 203), never a blank page.
"""

import base64
import json
import os
import resource
import sys
import time
import zlib
from pathlib import Path

CHROMIUM = "/usr/bin/chromium-browser"  # sandbox_render's VINCICODER_CHROMIUM_EXECUTABLE
NAMES = ("page", "page_p", "page_p_1")
# The sandbox unit stops at 30 s: three screenshots get 8 s each (official: 60 s).
TIMEOUT = 8000
MAX_PIXELS = 83_000_000  # sandbox_render.MAX_PIXELS
MAX_PNG_BYTES = 32 * 1024**2  # sandbox_render.MAX_PNG_BYTES
# A stack above this, base64-encoded in the sandbox response, exceeded the transport
# limit and failed the whole eval twice (2026-10-15/16, inputs above 1 MP). Such a
# page now fails only itself. The largest render of the completed C-lora and RL
# step-80 Design2Code evals is 2.8 MB.
MAX_RESPONSE_PNG_BYTES = 12 * 1024**2
ENVIRONMENT_DEFECT = 203  # 200..245: the sandbox wrapper stops the run


def launch(p):
    return p.chromium.launch(
        executable_path=CHROMIUM, args=["--no-sandbox", "--disable-dev-shm-usage"]
    )


def preflight() -> None:
    """The Playwright driver and Chromium start once before any page, so a
    broken runtime stops the run instead of yielding blank screenshots."""
    from playwright.sync_api import sync_playwright

    try:
        with sync_playwright() as p:
            launch(p).close()
    except Exception as error:
        print(f"Playwright/Chromium did not start: {error}", file=sys.stderr)
        raise SystemExit(ENVIRONMENT_DEFECT) from error


def screenshot(html, png):
    """Design2Code's screenshot protocol (metrics/screenshot_single.py): a
    full-page Chromium screenshot of the file:// page, animations disabled; on
    any error the blank 1280x960 white page, and the error is returned."""
    from PIL import Image
    from playwright.sync_api import sync_playwright

    try:
        with sync_playwright() as p:
            browser = launch(p)
            page = browser.new_page()
            page.goto(Path(html).resolve().as_uri(), timeout=TIMEOUT)
            page.screenshot(
                path=png, full_page=True, animations="disabled", timeout=TIMEOUT
            )
            browser.close()
    except Exception as error:
        Image.new("RGB", (1280, 960), color="white").save(png)
        return str(error)[:300]
    return None


def main() -> None:
    if os.environ.get("VINCICODER_SANDBOX") != "1" or Path.cwd() != Path("/job"):
        raise RuntimeError("Design2Code worker requires the isolated /job sandbox")
    # No RLIMIT_AS: Chromium reserves large virtual ranges; the cgroup bounds memory.
    resource.setrlimit(resource.RLIMIT_CPU, (25, 25))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_PNG_BYTES, MAX_PNG_BYTES))
    resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))
    from PIL import Image

    start = time.monotonic()
    request = json.loads(Path("program.txt").read_text())
    pages = json.loads(zlib.decompress(base64.b64decode(request["pages"])))
    Path("rick.jpg").write_bytes(base64.b64decode(request["rick"]))
    preflight()
    errors = []
    for name, html in zip(NAMES, pages):
        Path(name + ".html").write_text(html, encoding="utf-8")
        errors.append(screenshot(name + ".html", name + ".png"))
    shots = [Image.open(name + ".png").convert("RGB") for name in NAMES]
    report = {
        "sizes": [list(shot.size) for shot in shots],
        "errors": errors,
        "seconds": round(time.monotonic() - start, 2),
    }
    width, height = max(s.width for s in shots), sum(s.height for s in shots)
    # ponytail: a page taller than ~21,600 px exceeds the sandbox's PNG limits and is
    # scored as a failed render; split the stack into programs if that matters.
    if width * height <= MAX_PIXELS:
        stack = Image.new("RGB", (width, height), "white")
        top = 0
        for shot in shots:
            stack.paste(shot, (0, top))
            top += shot.height
        try:
            stack.save("render.png", compress_level=1)
        except OSError:  # RLIMIT_FSIZE
            Path("render.png").unlink(missing_ok=True)
    if (
        not Path("render.png").is_file()
        or Path("render.png").stat().st_size > MAX_RESPONSE_PNG_BYTES
    ):
        Path("render.png").unlink(missing_ok=True)
        report["oversize"] = True
    Path("result.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
