"""Local sandbox runner: no-network/PID/mount isolated (bubblewrap + systemd-run)
generated-code renderer with bounded lifetime."""

from __future__ import annotations

import os
import platform
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from uuid import uuid4

from tricoder.sandbox.errors import RenderInfrastructureError


class SandboxRenderer:
    def __init__(
        self,
        *,
        runtime: Path | None = None,
        worker: Path | None = None,
        browser_root: Path | None = None,
        tex_root: Path | None = None,
        timeout: float = 30,
    ):
        self.runtime = runtime or Path(sys.prefix)
        self.worker = worker or Path(__file__).resolve().with_name("render_worker.py")
        self.browser_root = browser_root
        self.tex_root = tex_root
        if not 1 <= timeout <= 60:
            raise ValueError("renderer timeout must be 1..60 seconds")
        self.timeout = timeout
        self.bwrap = shutil.which("bwrap")
        if self.bwrap is None:
            raise RenderInfrastructureError(
                "bubblewrap is required; no unsandboxed fallback"
            )
        self.systemd_run = shutil.which("systemd-run")
        if self.systemd_run is None:
            raise RenderInfrastructureError(
                "delegated cgroup memory/PID limits require systemd-run"
            )

    def command(self, job: Path, language: str) -> list[str]:
        command = [
            self.bwrap,
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind",
            "/lib",
            "/lib",
            "--ro-bind",
            "/lib64",
            "/lib64",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--ro-bind",
            "/etc/ld.so.cache",
            "/etc/ld.so.cache",
            "--tmpfs",
            "/tmp",
            "--ro-bind",
            str(self.runtime),
            "/runtime",
            "--ro-bind",
            str(self.worker),
            "/renderer.py",
            "--bind",
            str(job),
            "/job",
            "--chdir",
            "/job",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "PATH",
            "/runtime/bin:/usr/bin",
            "--setenv",
            "VINCICODER_SANDBOX",
            "1",
            "--setenv",
            "MPLBACKEND",
            "Agg",
            "--setenv",
            "MPLCONFIGDIR",
            "/tmp/matplotlib",
            "--setenv",
            "OMP_NUM_THREADS",
            "1",
            "--setenv",
            "OPENBLAS_NUM_THREADS",
            "1",
        ]
        if self.browser_root is not None:
            command += [
                "--ro-bind",
                str(self.browser_root),
                "/browsers",
                "--setenv",
                "PLAYWRIGHT_BROWSERS_PATH",
                "/browsers",
            ]
        if self.tex_root is not None:
            if not self.tex_root.is_dir() or self.tex_root.is_symlink():
                raise RenderInfrastructureError("TeX runtime must be a real directory")
            command += [
                "--ro-bind",
                str(self.tex_root),
                "/tex",
                "--setenv",
                "PATH",
                "/tex/usr/bin:/runtime/bin:/usr/bin",
                "--setenv",
                "TEXMFCNF",
                "/tex/etc/texlive/web2c",
                "--setenv",
                "TEXMFROOT",
                "/tex/usr/share/texlive",
                "--setenv",
                "TEXMF",
                "/tex/usr/share/texlive/texmf-dist",
                "--setenv",
                "TEXMFSYSVAR",
                "/tex/var/lib/texmf",
                "--setenv",
                "TEXMFVAR",
                "/tmp/texmf-var",
                "--setenv",
                "TEXMFCONFIG",
                "/tmp/texmf-config",
                "--setenv",
                "TEXINPUTS",
                "/tex/usr/share/texlive/texmf-dist/tex//:",
                "--setenv",
                "TFMFONTS",
                "/tex/usr/share/texlive/texmf-dist/fonts/tfm//:",
                "--setenv",
                "T1FONTS",
                "/tex/usr/share/texlive/texmf-dist/fonts/type1//:",
                "--setenv",
                "TEXFORMATS",
                "/tex/var/lib/texmf/web2c/pdftex:",
            ]
        # Some managed Python builds ship an older private glibc loader. Cairo/Chromium use
        # host libraries: use the host loader consistently instead of mixing
        # private ld.so with host libc (GLIBC_2.35 errors).
        machine = platform.machine()
        loaders = {
            "x86_64": "/lib64/ld-linux-x86-64.so.2",
            "aarch64": "/lib/ld-linux-aarch64.so.1",
        }
        if machine not in loaders or not Path(loaders[machine]).is_file():
            raise RenderInfrastructureError("unsupported host dynamic loader")
        private_lib = str(Path(sysconfig.get_config_var("LIBDIR") or "/usr/lib"))
        if not private_lib.startswith("/usr/"):
            try:
                private_lib = (
                    "/runtime/" + Path(private_lib).relative_to(self.runtime).as_posix()
                )
            except ValueError as error:
                base_library = Path(sys.base_prefix) / "lib"
                if (
                    Path(private_lib) != base_library
                    or not base_library.is_dir()
                    or base_library.is_symlink()
                ):
                    raise RenderInfrastructureError(
                        "Python shared libraries must belong to a read-only runtime mount"
                    ) from error
                command += ["--ro-bind", str(base_library), "/python-lib"]
                private_lib = "/python-lib"
        libraries = "/usr/lib64:/lib64:/usr/lib:/lib:" + private_lib
        if machine == "aarch64":
            libraries = "/usr/lib/aarch64-linux-gnu:/lib/aarch64-linux-gnu:" + libraries
        if self.tex_root:
            libraries = "/tex/usr/lib64:" + libraries
            if machine == "aarch64":
                libraries = "/tex/usr/lib/aarch64-linux-gnu:" + libraries
            command += ["--setenv", "LD_LIBRARY_PATH", libraries]
        return command + [
            loaders[machine],
            "--library-path",
            libraries,
            "/runtime/bin/python",
            "/renderer.py",
            language,
        ]

    def bounded_command(self, job: Path, language: str) -> list[str]:
        return [
            self.systemd_run,
            "--user",
            "--wait",
            "--pipe",
            "--collect",
            "--quiet",
            "--unit=vincicoder-render-" + uuid4().hex,
            "--property=MemoryMax=8G",
            "--property=MemorySwapMax=0",
            "--property=TasksMax=128",
            "--property=RuntimeMaxSec=" + str(self.timeout),
            "--property=KillMode=control-group",
            "--",
            *self.command(job, language),
        ]

    def preflight(self, languages=("python", "svg", "html", "latex")) -> dict:
        probes = {
            "python": "import matplotlib.pyplot as plt\nplt.plot([0,1]);plt.show()",
            "svg": '<svg xmlns="http://www.w3.org/2000/svg"><rect width="16" height="16"/></svg>',
            "html": "<html><body>runtime preflight</body></html>",
            "latex": r"\documentclass{article}\begin{document}$x=1$\end{document}",
        }
        sizes = {}
        for language in languages:
            if language not in probes:
                raise ValueError("unknown preflight language")
            image = self(language, probes[language])
            if image is None:
                raise RenderInfrastructureError(
                    f"{language} runtime preflight failed; do not score infrastructure failures as model errors"
                )
            sizes[language] = image.size
            image.close()
        return sizes

    def __call__(self, language: str, code: str):
        from PIL import Image

        if language not in {"python", "svg", "html", "latex"}:
            return None
        if len(code.encode()) > 4 * 1024**2:
            return None
        with tempfile.TemporaryDirectory(prefix="vincicoder-render-") as temporary:
            job = Path(temporary)
            (job / "program.txt").write_text(code)
            # No inherited proxy, credentials, PYTHONPATH or user HOME.
            environment = {"PATH": "/usr/bin:/bin"}
            # Only the host cgroup supervisor needs its local user bus; bwrap's
            # --clearenv and unshared network never expose it to generated code.
            for variable in ("XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS"):
                if variable in os.environ:
                    environment[variable] = os.environ[variable]
            with (job / "worker.log").open("wb") as log:
                process = subprocess.Popen(
                    self.bounded_command(job, language),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    start_new_session=True,
                )
                try:
                    returncode = process.wait(timeout=self.timeout)
                except subprocess.TimeoutExpired:
                    returncode = -1
                finally:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
            diagnostics = (job / "worker.log").read_text(errors="replace")
            if "Failed to connect" in diagnostics or "Failed to start" in diagnostics:
                raise RenderInfrastructureError(diagnostics[:400])
            output = job / "render.png"
            if (
                returncode
                or output.is_symlink()
                or not output.is_file()
                or output.stat().st_size > 32 * 1024**2
            ):
                return None
            with Image.open(output) as image:
                if image.width * image.height > 83_000_000:
                    return None
                image.load()
                return image.convert("RGB")
