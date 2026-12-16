"""Sandbox-service renderer: generated code never runs in the caller's container.

Programs are sent to an execution service ("executor") through a command-line
client that speaks a JSONL protocol (one request per line in, one response per
line out; see `tricoder/sandbox/local_executor.py` for a reference
implementation that runs requests as local subprocesses). Inside the executor a
trusted wrapper creates an unprivileged, network-private, cgroup-bounded system
service. Only a bounded PNG is returned; archive auto-extraction is
deliberately unused. All-language preflight must pass before the renderer can
score RL rollouts.

"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import re
import signal
import struct
import subprocess
import tarfile
import tempfile
import textwrap
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from uuid import uuid4

from tricoder.sandbox.errors import RenderInfrastructureError

MAX_PNG_BYTES = 32 * 1024**2
MAX_PIXELS = 83_000_000
MAX_REQUEST_BYTES = 1024**2
# A program too large for one sandbox request is the program's failure, as the
# oversized drawing is (FigCodeBench: degenerate 16k-token outputs).
TOO_LARGE = {"executed": False, "error": "program exceeds the sandbox request limit"}


class RequestTooLarge(ValueError):
    """The request would exceed the sandbox service limit (MAX_REQUEST_BYTES)."""


# Evaluation workers may also return one small JSON report (scorer metrics).
MAX_REPORT_BYTES = 64 * 1024
MARKER = "TRICODER_PNG:"
# Modules that released reference programs or the renderer need. A missing one
# is an environment defect that stops training; any other missing module is
# the generated program's own failure (reward zero), as upstream would score it.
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
# Service/transport failures (no guest verdict) are retried; a guest's own
# verdict, or a missing environment, is deterministic and never retried.
TRANSIENT_FAILURES = (
    "sandbox did not return execution output",
    "sandbox client deadline expired",
    "sandbox transport failed",
    # A wrapper that died before printing any verdict (e.g. its VM was killed)
    # is retried too; a real environment defect still stops after the retries.
    "sandbox trusted renderer wrapper failed",
)
RETRY_DELAYS = (2, 8, 32)
# The sandbox service out of VMs for our client id is capacity, not a fault: wait it out
# (a lease outage once ended five runs in their reward preflight).
LEASE_FAILURE = "VM_LEASE_ERROR"
LEASE_PATIENCE, LEASE_POLL = 7200, 60


def lease_retry(call):
    """call(), repeated about every LEASE_POLL s (jittered, so concurrent
    renders do not retry in lockstep) while sandbox cannot lease a VM, for at most
    LEASE_PATIENCE s; other failures propagate unchanged."""
    deadline = time.monotonic() + LEASE_PATIENCE
    while True:
        try:
            return call()
        except RenderInfrastructureError as error:
            if LEASE_FAILURE not in str(error) or time.monotonic() > deadline:
                raise
            time.sleep(LEASE_POLL * random.uniform(0.5, 1.5))


# Runtime archives live in the object store under one namespace
# (store://tricoder/<archive name>/runtime.tar.gz).
RUNTIME_PATTERN = r"store://tricoder/[A-Za-z0-9_-]+/runtime\.tar\.gz"


def decode_result(document):
    """Parse only the declared PNG; never extract arbitrary returned files."""
    return decode_document(document)[0]


def decode_document(document):
    """The declared PNG (or None for a failed program) and the optional report."""
    from PIL import Image

    if not isinstance(document, dict):
        raise RenderInfrastructureError("sandbox response must be an object")
    output = document.get("output")
    if not isinstance(output, dict):
        detail = json.dumps(document.get("error", "no service error detail"))[:4096]
        raise RenderInfrastructureError(
            "sandbox did not return execution output: " + detail
        )
    process = output.get("process_output")
    if not isinstance(process, dict) or type(process.get("exitCode")) is not int:
        raise RenderInfrastructureError("sandbox process status missing")
    lines = process.get("stdout")
    printed = (
        [x for x in lines if isinstance(x, str) and x.startswith(MARKER)]
        if isinstance(lines, list)
        else []
    )
    # The verdict line is printed only by the trusted wrapper (programs write to
    # their unit's log), after its program finished; a failure past it, e.g.
    # killed while removing the runtime, keeps that verdict (Design2Code
    # cc799da7 died on one such program_failed line).
    if process["exitCode"] and len(printed) != 1:
        # Only bounded guest output, never the credential-bearing client log.
        diagnostic = []
        for field in ("stderr", "stdout"):
            lines = process.get(field)
            if isinstance(lines, list):
                selected = lines if len(lines) <= 4 else lines[:1] + lines[-3:]
                for line in selected:
                    if isinstance(line, str):
                        diagnostic.append(
                            line
                            if len(line) <= 4096
                            else line[:512] + "\n...[truncated]...\n" + line[-3500:]
                        )
        detail = "\n".join(diagnostic)[:4096]
        raise RenderInfrastructureError(
            "sandbox trusted renderer wrapper failed: " + detail
        )
    if not isinstance(lines, list) or not all(isinstance(x, str) for x in lines):
        raise RenderInfrastructureError("sandbox stdout contract differs")
    payloads = [x[len(MARKER) :] for x in lines if x.startswith(MARKER)]
    if len(payloads) != 1:
        raise RenderInfrastructureError("sandbox requires exactly one render result")
    try:
        result = json.loads(payloads[0])
        if not isinstance(result, dict):
            raise ValueError("render result must be an object")
        if "batch" in result:
            if not isinstance(result["batch"], list) or set(result) != {"batch"}:
                raise ValueError("render batch must be a list")
            return [decode_result_entry(entry) for entry in result["batch"]]
        return decode_result_entry(result)
    except (ValueError, KeyError, TypeError, OSError) as error:
        raise RenderInfrastructureError("invalid sandbox render result") from error


def decode_result_entry(result):
    """One guest verdict: (RGB image or None, report or None)."""
    from PIL import Image

    try:
        if not isinstance(result, dict):
            raise ValueError("render result must be an object")
        report = result.get("result_json")
        if report is not None:
            if not isinstance(report, str) or len(report) > MAX_REPORT_BYTES:
                raise ValueError("evaluation report exceeds limit")
            try:  # a generated program may itself write /job/result.json
                report = json.loads(report)
            except ValueError:
                report = None
            if not isinstance(report, dict):
                report = None
        if result.get("status") == "program_failed":
            return None, report
        if result.get("status") != "rendered":
            raise ValueError("unknown render status")
        encoded = result["png_base64"]
        if (
            not isinstance(encoded, str)
            or len(encoded) > ((MAX_PNG_BYTES + 2) // 3) * 4
        ):
            raise ValueError("encoded PNG exceeds limit")
        raw = base64.b64decode(encoded, validate=True)
        if (
            not raw.startswith(b"\x89PNG\r\n\x1a\n")
            or raw[12:16] != b"IHDR"
            or len(raw) > MAX_PNG_BYTES
            or hashlib.sha256(raw).hexdigest() != result["sha256"]
        ):
            raise ValueError("PNG bytes/hash differ")
        width, height = struct.unpack(">II", raw[16:24])
        if not 0 < width * height <= MAX_PIXELS:
            # An oversized drawing is the program's failure (visual 0), as the
            # local reward's pixel limit makes it; research ab1bea8b died here.
            return None, report
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != "PNG" or image.size != (width, height):
                raise ValueError("invalid PNG dimensions")
            image.load()
            return image.convert("RGB"), report
    except (ValueError, KeyError, TypeError, OSError) as error:
        raise RenderInfrastructureError("invalid sandbox render result") from error


def vm_wrapper(
    language, timeout, *, runtime_uri=None, runtime_sha256=None, inputs=None
):
    """Trusted supervisor; generated text is a file, never a shell argument."""
    setup = ""
    runtime_command = ""
    if runtime_uri:
        setup = f"""import tarfile
archive=pathlib.Path({runtime_uri.removeprefix("store://")!r})
checksum=hashlib.sha256()
with archive.open("rb") as stream:
    for block in iter(lambda:stream.read(8*1024**2),b""):
        checksum.update(block)
if checksum.hexdigest()!={runtime_sha256!r}:
    raise RuntimeError("sandbox runtime SHA differs")
runtime=pathlib.Path(tempfile.mkdtemp(prefix="tricoder-runtime-",dir="/tmp"))
total=0
seen=set()
with tarfile.open(archive,"r:gz") as source:
    for member in source:
        relative=pathlib.PurePosixPath(member.name)
        total+=member.size
        if not member.isfile() or relative.is_absolute() or ".." in relative.parts or not relative.parts or relative.parts[0] not in ("tex","python") or member.name in seen or total>2*1024**3 or len(seen)>=20000:
            raise RuntimeError("sandbox runtime archive member rejected")
        seen.add(member.name)
        target=runtime/pathlib.Path(*relative.parts)
        target.parent.mkdir(parents=True,exist_ok=True)
        with source.extractfile(member) as data,target.open("xb") as output:
            shutil.copyfileobj(data,output,1024**2)
        os.chmod(target,0o755 if member.mode&0o111 else 0o644)
os.chmod(runtime,0o755)
archive.unlink()
for name,payload in {inputs!r}.items():
    pathlib.Path(name).write_bytes(base64.b64decode(payload,validate=True))
pathlib.Path("/tex").mkdir(exist_ok=True)
pathlib.Path("/runtime-python").mkdir(exist_ok=True)
"""
        runtime_command = """command[command.index("--"):command.index("--")]=[
"--property=BindReadOnlyPaths="+str(runtime/"tex")+":/tex "+str(runtime/"python")+":/runtime-python"]
command[command.index("PATH=/usr/bin:/bin")]="PATH=/tex/usr/bin:/usr/bin:/bin"
command[command.index("python3"):command.index("python3")]=[
"PYTHONPATH=/runtime-python","LD_LIBRARY_PATH=/tex/usr/lib64:/usr/lib64:/lib64",
"VINCICODER_CHROMIUM_EXECUTABLE=/usr/bin/chromium-browser",
"TMPDIR=/job","TEXMFCNF=/tex/etc/texlive/web2c","TEXMFROOT=/tex/usr/share/texlive",
"TEXMF=/tex/usr/share/texlive/texmf-dist","TEXMFSYSVAR=/tex/var/lib/texmf",
"TEXMFVAR=/job/texmf-var","TEXMFCONFIG=/job/texmf-config",
"TEXINPUTS=/tex/usr/share/texlive/texmf-dist/tex//:",
"TFMFONTS=/tex/usr/share/texlive/texmf-dist/fonts/tfm//:",
"T1FONTS=/tex/usr/share/texlive/texmf-dist/fonts/type1//:",
"TEXFORMATS=/tex/var/lib/texmf/web2c/pdftex:"]
"""
    runtime_command = textwrap.indent(runtime_command, "        ")
    return f"""import os,re,json,subprocess,tempfile,pathlib,hashlib,base64,shutil
{setup}
def render(source):
    job=pathlib.Path(tempfile.mkdtemp(prefix="tricoder-render-",dir="/tmp"))
    try:
        shutil.copyfile(source,job/"program.txt")
        shutil.copyfile("renderer.py",job/"renderer.py")
        for name in ("program.txt","renderer.py"):
            os.chown(job/name,65534,65534)
        os.chown(job,65534,65534)
        os.chmod(job,0o700)
        pathlib.Path("/job").mkdir(exist_ok=True)
        unit="tricoder-render-"+job.name.removeprefix("tricoder-render-")
        command=["systemd-run","--wait","--pipe","--quiet","--collect","--unit="+unit,
        "--property=User=65534","--property=Group=65534",
        "--property=PrivateNetwork=yes","--property=PrivateDevices=yes",
        "--property=ProtectSystem=strict","--property=ProtectHome=yes",
        "--property=NoNewPrivileges=yes","--property=CapabilityBoundingSet=",
        "--property=MemoryMax=8G","--property=MemorySwapMax=0",
        "--property=TasksMax=128","--property=RuntimeMaxSec={timeout}",
        "--property=KillMode=control-group","--property=LimitFSIZE={MAX_PNG_BYTES}",
        "--property=LimitNOFILE=256","--property=BindPaths="+str(job)+":/job",
        "--property=ReadWritePaths=/job","--property=WorkingDirectory=/job",
        "--","/usr/bin/env","-i","PATH=/usr/bin:/bin","HOME=/job",
        "VINCICODER_SANDBOX=1","MPLBACKEND=Agg","MPLCONFIGDIR=/job/matplotlib",
        "OMP_NUM_THREADS=1","OPENBLAS_NUM_THREADS=1",
        "python3","/job/renderer.py",{language!r}]
{runtime_command}
        with (job/"worker.log").open("wb") as log:
            try:
                completed=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout={timeout + 5})
                status=completed.returncode
            except subprocess.TimeoutExpired:
                status=124
            finally:
                subprocess.run(["systemctl","stop",unit],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5)
        try:  # a program owns /job and may delete the log in it
            diagnostic=(job/"worker.log").read_bytes()[-4096:].decode(errors="replace")
        except OSError:
            diagnostic="worker log removed by the program"
        # A missing package is named undotted; a missing submodule of an
        # installed one (mpl_toolkits.basemap) is the program's own failure.
        # systemd-run's own phrases only: programs print "Failed to connect".
        missing={{name for name in re.findall(r"No module named '([^']+)'",diagnostic) if "." not in name}}
        if 200<=status<=245 or any(x in diagnostic for x in ("Failed to connect to bus","Failed to start transient","Failed at step")) or missing&set({ENVIRONMENT_MODULES!r}):
            raise RuntimeError("renderer infrastructure missing: "+diagnostic[-1600:])
        output=job/"render.png"
        report=job/"result.json"
        extra={{}}
        if report.is_file() and not report.is_symlink() and report.stat().st_size<={MAX_REPORT_BYTES}:
            extra["result_json"]=report.read_text(errors="replace")
        result={{"status":"program_failed","exit_code":status,"diagnostic":diagnostic[-400:],**extra}}
        if status==0 and output.is_file() and not output.is_symlink() and output.stat().st_size<={MAX_PNG_BYTES}:
            raw=output.read_bytes()
            result={{"status":"rendered","png_base64":base64.b64encode(raw).decode(),"sha256":hashlib.sha256(raw).hexdigest(),**extra}}
        return result
    finally:
        shutil.rmtree(job)
try:
    # One archive download serves every program of a batch; each program
    # still runs alone in its own fresh unit and /job directory.
    batch=pathlib.Path("programs.json")
    if batch.is_file():
        print({MARKER!r}+json.dumps({{"batch":[render(name) for name in json.loads(batch.read_text())]}}))
    else:
        print({MARKER!r}+json.dumps(render("program.txt")))
finally:
    if "runtime" in globals():
        shutil.rmtree(runtime)
"""


class ServiceRenderer:
    def __init__(
        self,
        *,
        cli: Path,
        worker: Path,
        client_id=None,
        timeout=30,
        runtime_uri=None,
        runtime_sha256=None,
        python_runtime_uri=None,
        python_runtime_sha256=None,
        browser_runtime_uri=None,
        browser_runtime_sha256=None,
        pyplot_runtime_uri=None,
        pyplot_runtime_sha256=None,
        diagnostic_dir=None,
    ):
        # FigCodeBench LaTeX: the official 120 s compile, then rasterization.
        if type(timeout) is not int or not 1 <= timeout <= 150:
            raise ValueError("sandbox timeout must be an integer in 1..150")
        self.cli = Path(cli).resolve(strict=True)
        self.worker = Path(worker).resolve(strict=True)
        if (
            not self.cli.is_file()
            or not os.access(self.cli, os.X_OK)
            or not self.worker.is_file()
        ):
            raise RenderInfrastructureError("sandbox CLI/worker must exist")
        client_id = client_id or os.environ.get("TRICODER_SANDBOX_CLIENT_ID", "tricoder")
        if not client_id or not isinstance(client_id, str):
            raise ValueError("sandbox client identity required")
        self.client_id, self.timeout = client_id, timeout
        for uri, checksum in (
            (runtime_uri, runtime_sha256),
            (python_runtime_uri, python_runtime_sha256),
            (browser_runtime_uri, browser_runtime_sha256),
            (pyplot_runtime_uri, pyplot_runtime_sha256),
        ):
            if (uri is None) != (checksum is None):
                raise ValueError("sandbox runtime URI and SHA must be paired")
            if uri is not None and (
                not isinstance(uri, str)
                or re.fullmatch(RUNTIME_PATTERN, uri) is None
                or not isinstance(checksum, str)
                or re.fullmatch(r"[0-9a-f]{64}", checksum) is None
            ):
                raise ValueError(
                    "sandbox runtime must be a pinned archive in the authorized namespace"
                )
        if python_runtime_uri is not None and runtime_uri is None:
            raise ValueError("a Python runtime only supplements the all-language one")
        self.runtime_uri, self.runtime_sha256 = runtime_uri, runtime_sha256
        # Every language but LaTeX uses the smaller Python-payload archive
        # (squarify, RDKit/Indigo, Playwright; SVG/HTML renders pixel-identical
        # and ~2x faster). The TeX archive is too large to also carry chemistry.
        self.python_runtime_uri = python_runtime_uri
        self.python_runtime_sha256 = python_runtime_sha256
        # Smallest-archive routing: every request downloads and unpacks its
        # archive (~8 s for 90 MB, ~3 s with none). SVG needs only the VM's
        # cairosvg, charts only squarify, HTML only Playwright; RDKit/Indigo
        # programs keep the chemistry archive and LaTeX the TeX one.
        self.routes = None
        if browser_runtime_uri is not None or pyplot_runtime_uri is not None:
            if None in (browser_runtime_uri, pyplot_runtime_uri, python_runtime_uri):
                raise ValueError(
                    "smallest-archive routing needs every renderer archive"
                )
            self.routes = {
                "latex": (runtime_uri, runtime_sha256),
                "chem": (python_runtime_uri, python_runtime_sha256),
                "html": (browser_runtime_uri, browser_runtime_sha256),
                "python": (pyplot_runtime_uri, pyplot_runtime_sha256),
                "svg": (None, None),
            }
        self.diagnostic_dir = None if diagnostic_dir is None else Path(diagnostic_dir)
        if self.diagnostic_dir is not None and (
            not self.diagnostic_dir.is_absolute()
            or not self.diagnostic_dir.is_dir()
            or any(
                path.is_symlink()
                for path in (self.diagnostic_dir, *self.diagnostic_dir.parents)
            )
        ):
            raise ValueError(
                "sandbox diagnostics must use an existing owned non-symlink directory"
            )

    def route(self, language, code):
        """The archive key a program renders with (None: legacy selection)."""
        if self.routes is None:
            return None
        chemistry = language == "python" and ("rdkit" in code or "indigo" in code)
        return "chem" if chemistry else language

    def request(self, language, code, batch=None):
        """One sandbox request; `batch` lists programs sharing `code`'s archive."""
        uri, checksum = self.runtime_uri, self.runtime_sha256
        if self.routes is not None:
            uri, checksum = self.routes[self.route(language, code)]
        elif language != "latex" and self.python_runtime_uri:
            uri, checksum = self.python_runtime_uri, self.python_runtime_sha256
        files = {"renderer.py": self.worker.read_bytes()}
        if batch is None:
            files["program.txt"] = code.encode()
        else:
            names = [f"program{index}.txt" for index in range(len(batch))]
            files.update({name: text.encode() for name, text in zip(names, batch)})
            files["programs.json"] = json.dumps(names).encode()
        extra = 0 if batch is None else (len(batch) - 1) * (self.timeout + 5)
        if uri:
            inputs = {
                name: base64.b64encode(payload).decode()
                for name, payload in files.items()
            }
            snippet = vm_wrapper(
                language,
                self.timeout,
                runtime_uri=uri,
                runtime_sha256=checksum,
                inputs=inputs,
            )
            if len(snippet.encode()) > MAX_REQUEST_BYTES:
                raise RequestTooLarge("sandbox code request exceeds service limit")
            return {
                "code": {"code_snippet": {"language": "PYTHON", "snippet": snippet}},
                "env": {
                    "directory_content": {"file_sources": [{"path": uri}]}
                },
                "timeout_secs": self.timeout + 90 + extra,
                "mem_limit": "10G",
                "uuid": str(uuid4()),
            }
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:gz") as stream:
            for name, payload in files.items():
                entry = tarfile.TarInfo(name)
                entry.size = len(payload)
                entry.mode = 0o600
                stream.addfile(entry, io.BytesIO(payload))
        payload = archive.getvalue()
        if len(payload) > MAX_REQUEST_BYTES:
            raise RequestTooLarge("sandbox input archive exceeds service limit")
        return {
            "code": {
                "code_snippet": {
                    "language": "PYTHON",
                    "snippet": vm_wrapper(language, self.timeout),
                }
            },
            "env": {
                "directory_content": {
                    "files_archive": base64.b64encode(payload).decode()
                }
            },
            "timeout_secs": self.timeout + 15 + extra,
            "mem_limit": "10G",
            "uuid": str(uuid4()),
        }

    def __call__(self, language, code):
        return self.run(language, code)[0]

    def run(self, language, code):
        """(image or None, worker report or None) for one sandboxed program."""
        if (
            language not in {"python", "svg", "html", "latex"}
            or not isinstance(code, str)
            or len(code.encode()) > 4 * 1024**2
        ):
            return None, None
        for delay in (*RETRY_DELAYS, None):
            try:
                return lease_retry(lambda: self.run_once(language, code))
            except RequestTooLarge:
                return None, dict(TOO_LARGE)
            except RenderInfrastructureError as error:
                # ~2k programs per training step: rare service faults must not
                # end a run (research 3f8a29c8 died on one shim SSH_RUN_ERROR).
                if delay is None or not str(error).startswith(TRANSIENT_FAILURES):
                    raise
                time.sleep(delay)

    def run_batch(self, language, codes):
        """Programs sharing one archive in one sandbox request, results in order;
        a batch over the request limit is split in halves."""
        if not codes or any(
            not isinstance(code, str) or len(code.encode()) > 4 * 1024**2
            for code in codes
        ):
            raise ValueError("bounded program batch required")
        if len({self.route(language, code) for code in codes}) != 1:
            raise ValueError("a batch shares one renderer archive")
        for delay in (*RETRY_DELAYS, None):
            try:
                results = lease_retry(
                    lambda: self.run_once(language, codes[0], batch=list(codes))
                )
                if not isinstance(results, list) or len(results) != len(codes):
                    raise RenderInfrastructureError("sandbox batch result count differs")
                return results
            except RequestTooLarge:
                if len(codes) == 1:
                    return [(None, dict(TOO_LARGE))]
                half = len(codes) // 2
                return self.run_batch(language, codes[:half]) + self.run_batch(
                    language, codes[half:]
                )
            except RenderInfrastructureError as error:
                if delay is None or not str(error).startswith(TRANSIENT_FAILURES):
                    raise
                time.sleep(delay)

    def run_once(self, language, code, batch=None):
        request = self.request(language, code, batch)
        extra = 0 if batch is None else (len(batch) - 1) * (self.timeout + 5)
        with tempfile.TemporaryDirectory(prefix="tricoder-sandbox-") as temporary:
            job = Path(temporary)
            inputs, outputs = job / "requests.jsonl", job / "results.jsonl"
            inputs.write_text(json.dumps(request) + "\n")
            overhead = 120 if self.runtime_uri else 30
            command = [
                str(self.cli),
                "--client-id=" + self.client_id,
                "--timeout=" + str(self.timeout + overhead + extra),
                "execute-code-jsonl",
                "--input-jsonl=" + str(inputs),
                "--output-jsonl=" + str(outputs),
                "--max-concurrency=1",
                "--max-retries=0",
            ]
            # The trusted client authenticates to the sandbox service. None of its environment is
            # serialized to the VM; generated code gets env -i inside its unit.
            environment = dict(os.environ)
            for variable in (
                "LD_PRELOAD",
                "LD_LIBRARY_PATH",
                "PYTHONHOME",
                "PYTHONPATH",
            ):
                environment.pop(variable, None)
            with (job / "client.log").open("wb") as log:
                process = subprocess.Popen(
                    command,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    status = process.wait(timeout=self.timeout + overhead + extra + 10)
                except subprocess.TimeoutExpired as error:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    raise RenderInfrastructureError(
                        "sandbox client deadline expired"
                    ) from error
            if (
                status
                or not outputs.is_file()
                or outputs.is_symlink()
                or outputs.stat().st_size > 2 * MAX_PNG_BYTES
            ):
                raise RenderInfrastructureError(
                    "sandbox transport failed or exceeded output limit"
                )
            lines = outputs.read_text().splitlines()
            if len(lines) != 1:
                raise RenderInfrastructureError("sandbox must return one response")
            try:
                document = json.loads(lines[0])
            except ValueError as error:
                raise RenderInfrastructureError("invalid sandbox transport JSON") from error
            try:
                return decode_document(document)
            except RenderInfrastructureError:
                if self.diagnostic_dir is not None:
                    # Guest/service response only. Never serialize caller env,
                    # the authenticated client log or transport credentials.
                    diagnostic = {
                        "request_uuid": request["uuid"],
                        "program_sha256": hashlib.sha256(code.encode()).hexdigest(),
                        "runtime_path": request["env"]["directory_content"].get(
                            "file_sources"
                        ),
                        "response": document,
                    }
                    target = self.diagnostic_dir / (request["uuid"] + ".json")
                    with target.open("x") as stream:
                        json.dump(diagnostic, stream)
                raise

    def preflight(self, languages=("python", "svg", "html", "latex")):
        from tricoder.sandbox.local import SandboxRenderer

        return SandboxRenderer.preflight(self, languages)


class BatchingRenderer:
    """Coalesce concurrent single renders that share a large sandbox archive.

    Callers keep the one-program API. Requests for a batched route wait up to
    `linger` seconds for company and leave as one sandbox request of up to `size`
    programs (one archive download instead of `size`); other routes pass
    straight through. Each program still runs alone in its own sandbox unit.
    """

    def __init__(
        self, renderer, *, size=6, linger=0.5, routes=("latex", "html", "chem")
    ):
        if type(size) is not int or not 2 <= size <= 16:
            raise ValueError("render batch size must be in 2..16")
        self.renderer, self.size, self.linger = renderer, size, linger
        self.batched = frozenset(routes)
        self.lock = threading.Lock()
        self.pending = {}

    def __call__(self, language, code):
        return self.run(language, code)[0]

    def preflight(self, languages=("python", "svg", "html", "latex")):
        return self.renderer.preflight(languages)

    def run(self, language, code):
        route = self.renderer.route(language, code) if isinstance(code, str) else None
        if route not in self.batched:
            return self.renderer.run(language, code)
        future = Future()
        with self.lock:
            # A timer flushes only the batch it was started for, never a later one.
            generation, queue = self.pending.setdefault(route, (object(), []))
            queue.append((language, code, future))
            batch = self.pending.pop(route)[1] if len(queue) >= self.size else None
            if batch is None and len(queue) == 1:
                timer = threading.Timer(
                    self.linger, self.flush, args=(route, generation)
                )
                timer.daemon = True
                timer.start()
        if batch is not None:
            self.execute(batch)
        return future.result()

    def flush(self, route, generation):
        with self.lock:
            current = self.pending.get(route)
            batch = (
                self.pending.pop(route)[1]
                if current and current[0] is generation
                else None
            )
        if batch:
            self.execute(batch)

    def execute(self, batch):
        try:
            results = self.renderer.run_batch(
                batch[0][0], [code for _, code, _ in batch]
            )
        except BaseException as error:  # every waiter sees the batch failure
            for _, _, future in batch:
                future.set_exception(error)
            return
        for (_, _, future), result in zip(batch, results):
            future.set_result(result)
