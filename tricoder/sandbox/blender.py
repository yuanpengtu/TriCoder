"""3DCodeBench programs in a sandbox VM with the official Blender 5.0 tools.

The trusted supervisor (root in the VM) loop-mounts the pinned read-only
Blender 5.0.1 squashfs (tricoder/sandbox/blender_runtime.py) and runs the
official 3DCodeBench `core/render.py` and `core/export_glb.py` on the program,
each in its own unprivileged, network-private systemd unit, with the argument
lists of the official orchestrators. Generated code is a file, never a shell
argument. Only the two official logs, bounded PNG views and a bounded GLB
return, plus each unit's wall time and memory peak.

Budgets: the official orchestrators allow 240 s (render) and 180 s (export) on
a GPU host. The sandbox VM has two CPUs, so the render gets RENDER_BUDGET and results
record whether it overran the official 240 s; export keeps its official 180 s.
"""

from __future__ import annotations

import base64
import hashlib
import json
import lzma
import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from tricoder.sandbox.service import (
    lease_retry,
    RETRY_DELAYS,
    TRANSIENT_FAILURES,
)
from tricoder.sandbox.errors import RenderInfrastructureError

# The squashfs built by tricoder/sandbox/blender_runtime.py, stored under the
# object store (tricoder.io.storage); override with TRICODER_BLENDER_RUNTIME_URI.
RUNTIME_URI = os.environ.get(
    "TRICODER_BLENDER_RUNTIME_URI",
    "store://tricoder/blender501_sandbox_runtime_20261011b/runtime.sqfs",
)
RUNTIME_SHA256 = os.environ.get(
    "TRICODER_BLENDER_RUNTIME_SHA256",
    "3fc1bbaa54e967788b8c9ec373f73915580e861b3282cfc1d1fbc9df7bb64ed7",
)
# Official 3DCodeBench evaluator (github.com/gaoypeng/3dcodebench@42c7780e) core/
TOOLS = {
    "render.py": "0b026a835e385338b396604ccb48d2555ff3ef74786cb4ba80ff83f78fbc1934",
    "export_glb.py": "25a743fa50a42b762484e0e3d8809a60fa5ab31375fb50bb5e41261b8e36c478",
}
OFFICIAL_RENDER_SECONDS = 240
RENDER_BUDGET = 900
EXPORT_BUDGET = 180
VIEWS = ("Image_005.png", "Image_015.png", "Image_025.png", "Image_035.png")
MAX_PROGRAM_BYTES = 512 * 1024
MAX_PNG_BYTES = 8 * 1024**2
MAX_GLB_BYTES = 192 * 1024**2
# GLBs return xz-compressed on stdout (sandbox carried 40 MiB intact); dense meshes
# (AgaveMonocot: 50+ MB) do not fit a raw 16 MiB files_archive.
MAX_GLB_TRANSPORT = 40 * 1024**2
MARKER = "TRICODER_3DCB:"
# The limits every Blender unit runs under; the supervisor builds its systemd
# properties from these values and returns them as the attested controls.
CONTROLS = {
    "network_access": "denied",  # PrivateNetwork=yes
    "credential_access": "denied",  # nobody user, env -i, ProtectHome, no caps
    "wall_time_seconds": RENDER_BUDGET,
    "cpu_time_seconds": 2 * RENDER_BUDGET,  # two vCPUs for the whole budget
    "memory_bytes": 8 * 1024**3,
    "max_processes": 128,
    "max_output_bytes": MAX_GLB_BYTES,
}

SUPERVISOR = r"""import base64,hashlib,json,lzma,os,pathlib,re,shutil,subprocess,tempfile,time
image=pathlib.Path(IMAGE)
digest=hashlib.sha256()
with image.open("rb") as stream:
    for block in iter(lambda:stream.read(8*1024**2),b""):
        digest.update(block)
if digest.hexdigest()!=IMAGE_SHA256:
    raise RuntimeError("sandbox Blender runtime SHA differs")
# The working directory is RAM (tmpfs) in a 2 GB VM: keep the image and the
# job on the disk-backed root instead (frees ~320 MB for Blender).
disk=pathlib.Path(tempfile.mkdtemp(prefix="zv-3dcb-",dir="/var/tmp"))
local=disk/"runtime.sqfs"
shutil.copyfile(image,local)
image.unlink()  # sandbox must not return it
mount=pathlib.Path(tempfile.mkdtemp(prefix="zv-blender-",dir="/run"))
subprocess.run(["mount","-t","squashfs","-o","loop,ro,nodev,nosuid",str(local),str(mount)],check=True)
job=disk/"job"
job.mkdir()
def unit(name,tool,arguments,budget):
    command=["systemd-run","--wait","--pipe","--collect","--unit=zv-3dcb-"+name+"-"+job.name[-8:],
    "--property=User=65534","--property=Group=65534",
    "--property=PrivateNetwork=yes","--property=PrivateDevices=yes",
    "--property=ProtectSystem=strict","--property=ProtectHome=yes",
    "--property=NoNewPrivileges=yes","--property=CapabilityBoundingSet=",
    "--property=MemoryMax="+str(CONTROLS["memory_bytes"]),"--property=MemorySwapMax=0",
    "--property=TasksMax="+str(CONTROLS["max_processes"]),"--property=RuntimeMaxSec="+str(budget),
    "--property=LimitCPU="+str(CONTROLS["cpu_time_seconds"]),
    "--property=KillMode=control-group","--property=LimitFSIZE="+str(CONTROLS["max_output_bytes"]),
    "--property=LimitNOFILE=256","--property=BindPaths="+str(job)+":/job",
    "--property=ReadWritePaths=/job","--property=WorkingDirectory=/job",
    "--property=BindReadOnlyPaths="+str(mount/"blender")+":/blender",
    "--","/usr/bin/env","-i","PATH=/usr/bin:/bin","HOME=/job","TMPDIR=/job",
    "/blender/blender","--background","--factory-startup","-noaudio",
    "--python","/job/"+tool,"--",*arguments]
    start=time.time()
    with (job/(name+".log")).open("wb") as log:
        try:
            status=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=budget+30).returncode
        except subprocess.TimeoutExpired:
            status=124
        finally:
            subprocess.run(["systemctl","stop","zv-3dcb-"+name+"-"+job.name[-8:]],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10)
    tail=(job/(name+".log")).read_bytes()[-4000:].decode(errors="replace")
    peak=re.search(r"Memory peak: (\S+)",tail)
    return {"exit_code":status,"wall_s":round(time.time()-start,1),"memory_peak":peak.group(1) if peak else None,
            "oom_kill":"oom-kill" in tail,"log_tail":tail[-1500:]}
def official_log(path,wall,budget,missing):
    if path.is_file() and not path.is_symlink() and path.stat().st_size<=65536:
        return json.loads(path.read_text())
    # As the official orchestrators record a timed-out or crashed Blender.
    if wall>=budget:
        return {"status":"ERR_TIMEOUT","error":"Blender subprocess exceeded %ds"%budget}
    return {"status":"ERR_NOLOG","error":missing}
try:
    for name,payload in INPUTS.items():
        (job/name).write_bytes(base64.b64decode(payload,validate=True))
    (job/"renders").mkdir()
    (job/"glb").mkdir()
    for path in [job,*job.iterdir()]:
        os.chown(path,65534,65534)
    os.chmod(job,0o700)
    render=unit("render","render.py",["--blender-render","--script","/job/program.py","--output-dir","/job/renders",
        "--samples","64","--resolution","512","--engine","CYCLES"],RENDER_BUDGET)
    render["log"]=official_log(job/"renders"/"render_log.json",render["wall_s"],RENDER_BUDGET,
        "Blender exited without writing render_log.json (likely segfault)")
    if EXPORT:
        export=unit("export","export_glb.py",["--blender-export","--script","/job/program.py",
            "--out-glb","/job/glb/program.glb","--log-path","/job/glb/export_log.json"],EXPORT_BUDGET)
        export["log"]=official_log(job/"glb"/"export_log.json",export["wall_s"],EXPORT_BUDGET,
            "Blender exited without writing export_log.json")
    else:
        export={"log":{"status":"SKIPPED"}}
    views={}
    for view in VIEWS:
        path=job/"renders"/view
        if path.is_file() and not path.is_symlink() and path.stat().st_size<=MAX_PNG_BYTES:
            views[view]=base64.b64encode(path.read_bytes()).decode()
    glb=job/"glb"/"program.glb"
    packed=None
    # Only a GLB the official exporter reported complete (never a truncated one).
    if export["log"].get("status")=="OK" and glb.is_file() and not glb.is_symlink():
        data=glb.read_bytes()
        export["glb_bytes"]=len(data)
        packed=lzma.compress(data,preset=3)
        if len(packed)>MAX_GLB_TRANSPORT:
            export["glb_transport"]="too_large"
            packed=None
    print(MARKER+json.dumps({"render":render,"export":export,"views":views,"controls":CONTROLS,
        "glb":None if packed is None else base64.b64encode(packed).decode()}))
finally:
    shutil.rmtree(job,ignore_errors=True)
    subprocess.run(["umount",str(mount)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    shutil.rmtree(disk,ignore_errors=True)
"""
# Export only: SUPERVISOR without its render unit.
# SUPERVISOR itself stays byte-identical to the text the 3D evidence profile pins
# (configs/experiments.json approved_isolation_profile, supervisor 5139be07...).
_RENDER_START = SUPERVISOR.index('    render=unit("render"')
_RENDER_TAIL = '(likely segfault)")\n'
_RENDER_END = SUPERVISOR.index(_RENDER_TAIL, _RENDER_START) + len(_RENDER_TAIL)
SUPERVISOR_EXPORT_ONLY = (
    SUPERVISOR[:_RENDER_START]
    + '    render={"log":{"status":"SKIPPED"}}\n'
    + SUPERVISOR[_RENDER_END:]
)


def load_tools(root: Path) -> dict[str, bytes]:
    """The official render/export scripts from an extracted evaluator tree."""
    tools = {}
    for name, checksum in TOOLS.items():
        data = (root / "core" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise ValueError(f"3DCodeBench {name} differs from its pin")
        tools[name] = data
    return tools


def request(
    program: str,
    tools: dict[str, bytes],
    export: bool = True,
    budget: int = RENDER_BUDGET,
    render: bool = True,
) -> dict:
    """render=False exports only: the GLB of a program whose views exist already."""
    payload = program.encode()
    if not payload or len(payload) > MAX_PROGRAM_BYTES:
        raise ValueError("bounded non-empty program required")
    if not render and not export:
        raise ValueError("render or export required")
    inputs = {
        "program.py": base64.b64encode(payload).decode(),
        **{name: base64.b64encode(data).decode() for name, data in tools.items()},
    }
    constants = {
        "IMAGE": RUNTIME_URI.removeprefix("store://"),
        "IMAGE_SHA256": RUNTIME_SHA256,
        "INPUTS": inputs,
        "RENDER_BUDGET": budget,
        "EXPORT_BUDGET": EXPORT_BUDGET,
        "VIEWS": VIEWS,
        "MAX_PNG_BYTES": MAX_PNG_BYTES,
        "MAX_GLB_BYTES": MAX_GLB_BYTES,
        "MAX_GLB_TRANSPORT": MAX_GLB_TRANSPORT,
        "MARKER": MARKER,
        "CONTROLS": {
            **CONTROLS,
            "wall_time_seconds": budget,
            "cpu_time_seconds": 2 * budget,
        },
        "EXPORT": export,
    }
    header = "".join(f"{key}={value!r}\n" for key, value in constants.items())
    return {
        "code": {
            "code_snippet": {
                "language": "PYTHON",
                "snippet": header + (SUPERVISOR if render else SUPERVISOR_EXPORT_ONLY),
            }
        },
        "env": {
            "directory_content": {"file_sources": [{"path": RUNTIME_URI}]}
        },
        "timeout_secs": (budget if render else 0)
        + (EXPORT_BUDGET if export else 0)
        + 180,
        "mem_limit": "10G",
        "uuid": str(uuid4()),
    }


def decode(document) -> dict:
    """Official logs, unit stats, PNG views and GLB bytes of one program."""
    output = document.get("output") if isinstance(document, dict) else None
    if not isinstance(output, dict):
        detail = json.dumps(document.get("error", "no detail"))[:4096]
        raise RenderInfrastructureError(
            "sandbox did not return execution output: " + detail
        )
    lines = (output.get("process_output") or {}).get("stdout")
    printed = [x for x in lines or [] if isinstance(x, str) and x.startswith(MARKER)]
    if len(printed) != 1:
        raise RenderInfrastructureError("sandbox trusted renderer wrapper failed")
    result = json.loads(printed[0][len(MARKER) :])
    views = {}
    for name, payload in result["views"].items():
        data = base64.b64decode(payload, validate=True)
        if name not in VIEWS or not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RenderInfrastructureError("invalid sandbox view")
        views[name] = data
    glb = result["glb"]
    glb = None if glb is None else lzma.decompress(base64.b64decode(glb, validate=True))
    if glb is not None and (
        not glb.startswith(b"glTF") or len(glb) != result["export"].get("glb_bytes")
    ):
        raise RenderInfrastructureError("invalid sandbox GLB")
    render, export = result["render"], result["export"]
    render["official_overrun"] = (
        render["log"].get("latency_s") or 0
    ) > OFFICIAL_RENDER_SECONDS
    return {
        "render": render,
        "export": export,
        "views": views,
        "glb": glb,
        "controls": result["controls"],
    }


def execute(
    cli: Path,
    program: str,
    tools: dict[str, bytes],
    client_id=None,
    export: bool = True,
    budget: int = RENDER_BUDGET,
    retry_delays: tuple[int, ...] = RETRY_DELAYS,
    render: bool = True,
):
    """One program through the sandbox; transient service faults are retried."""
    client_id = client_id or os.environ.get("TRICODER_SANDBOX_CLIENT_ID", "tricoder")
    for delay in (*retry_delays, None):
        try:
            return lease_retry(
                lambda: execute_once(
                    cli, request(program, tools, export, budget, render), client_id
                )
            )
        except RenderInfrastructureError as error:
            if delay is None or not str(error).startswith(TRANSIENT_FAILURES):
                raise
            time.sleep(delay)


def execute_once(cli: Path, value: dict, client_id: str) -> dict:
    deadline = value["timeout_secs"] + 120
    with tempfile.TemporaryDirectory(prefix="zv-3dcb-sandbox-") as temporary:
        inputs, outputs = Path(temporary) / "in.jsonl", Path(temporary) / "out.jsonl"
        inputs.write_text(json.dumps(value) + "\n")
        command = [
            str(cli),
            "--client-id=" + client_id,
            f"--timeout={deadline}",
            "execute-code-jsonl",
            "--input-jsonl=" + str(inputs),
            "--output-jsonl=" + str(outputs),
            "--max-concurrency=1",
            "--max-retries=0",
        ]
        environment = {
            key: item
            for key, item in os.environ.items()
            if key not in ("LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONPATH")
        }
        with (Path(temporary) / "client.log").open("wb") as log:
            process = subprocess.Popen(
                command,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                status = process.wait(timeout=deadline + 30)
            except subprocess.TimeoutExpired as error:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise RenderInfrastructureError(
                    "sandbox client deadline expired"
                ) from error
        lines = outputs.read_text().splitlines() if outputs.is_file() else []
        if status or len(lines) != 1:
            raise RenderInfrastructureError("sandbox transport failed")
        return decode(json.loads(lines[0]))


def execute_local(tree: Path, program: str, tools: dict[str, bytes]) -> dict:
    """References only: the same runtime tree and official tools on this host.

    For released benchmark scripts that exceed the 2 GB sandbox VM (never for
    generated programs): network-less user namespace, fresh HOME, same
    budgets, same result shape (`runner` = local).
    """
    import resource

    with tempfile.TemporaryDirectory(prefix="zv-3dcb-local-") as temporary:
        job = Path(temporary)
        (job / "program.py").write_text(program)
        for name, data in tools.items():
            (job / name).write_bytes(data)
        (job / "renders").mkdir()
        (job / "glb").mkdir()

        def unit(tool, arguments, budget, log_path, missing):
            command = [
                "unshare",
                "-rn",
                "env",
                "-i",
                "PATH=/usr/bin:/bin",
                f"HOME={job}",
                f"TMPDIR={job}",
                str(tree / "blender/blender"),
                "--background",
                "--factory-startup",
                "-noaudio",
                "--python",
                str(job / tool),
                "--",
                *arguments,
            ]
            start = time.time()
            try:
                status = subprocess.run(
                    command, cwd=job, capture_output=True, timeout=budget
                ).returncode
            except subprocess.TimeoutExpired:
                status = 124
            wall = round(time.time() - start, 1)
            if log_path.is_file():
                log = json.loads(log_path.read_text())
            elif wall >= budget:
                log = {
                    "status": "ERR_TIMEOUT",
                    "error": "Blender subprocess exceeded %ds" % budget,
                }
            else:
                log = {"status": "ERR_NOLOG", "error": missing}
            peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            return {
                "exit_code": status,
                "wall_s": wall,
                "memory_peak": f"{peak / 1024:.0f}M",
                "oom_kill": False,
                "runner": "local",
                "log": log,
            }

        render = unit(
            "render.py",
            [
                "--blender-render",
                "--script",
                str(job / "program.py"),
                "--output-dir",
                str(job / "renders"),
                "--samples",
                "64",
                "--resolution",
                "512",
                "--engine",
                "CYCLES",
            ],
            RENDER_BUDGET,
            job / "renders/render_log.json",
            "Blender exited without writing render_log.json (likely segfault)",
        )
        export = unit(
            "export_glb.py",
            [
                "--blender-export",
                "--script",
                str(job / "program.py"),
                "--out-glb",
                str(job / "glb/program.glb"),
                "--log-path",
                str(job / "glb/export_log.json"),
            ],
            EXPORT_BUDGET,
            job / "glb/export_log.json",
            "Blender exited without writing export_log.json",
        )
        views = {
            v: (job / "renders" / v).read_bytes()
            for v in VIEWS
            if (job / "renders" / v).is_file()
        }
        glb = job / "glb/program.glb"
        data = (
            glb.read_bytes()
            if export["log"].get("status") == "OK" and glb.is_file()
            else None
        )
        if data is not None:
            export["glb_bytes"] = len(data)
        render["official_overrun"] = (
            render["log"].get("latency_s") or 0
        ) > OFFICIAL_RENDER_SECONDS
        return {
            "render": render,
            "export": export,
            "views": views,
            "glb": data,
            "controls": None,
        }
