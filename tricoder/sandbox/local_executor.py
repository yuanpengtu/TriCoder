"""Reference local executor for the sandbox JSONL protocol.

`tricoder.sandbox.service.ServiceRenderer` and `tricoder.sandbox.blender`
talk to an execution service through a command-line client:

    <cli> --client-id=ID --timeout=SECONDS execute-code-jsonl \
          --input-jsonl=IN --output-jsonl=OUT --max-concurrency=1 --max-retries=0

Each input line is one request:

    {"code": {"code_snippet": {"language": "PYTHON", "snippet": str}},
     "env": {"directory_content": {"file_sources": [{"path": "store://..."}]}
             | {"directory_content": {"files_archive": base64 tar.gz}},
     "timeout_secs": int, "mem_limit": "10G", "uuid": str}

and each output line is one response:

    {"output": {"process_output": {"exitCode": int, "stdout": [str], "stderr": [str]}}}
    or {"error": str}

This module implements that protocol by running every snippet with the local
Python interpreter in a fresh working directory. Files named by `file_sources`
are copied from the local object store (`tricoder.io.storage`) to their
scheme-less relative path inside that directory; `files_archive` is unpacked
there. The trusted wrappers sent by the renderers create unprivileged,
network-private systemd units (and the Blender wrapper loop-mounts a squashfs),
so the executor must run as root inside a disposable VM or container, exactly
as the wrappers expect of a sandbox service. Pass the path of a small shell
script that runs `python -m tricoder.sandbox.local_executor "$@"` as
`--sandbox-cli`.

For development without such a VM, use the bubblewrap-based renderer in
`tricoder.sandbox.local` (`--render-backend local`) for 2D/plot programs and
`tricoder.sandbox.blender.execute_local` for reference 3D programs.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath


def _stage(request: dict, job: Path) -> None:
    content = (request.get("env") or {}).get("directory_content") or {}
    for source in content.get("file_sources", []):
        from tricoder.io.storage import resolve

        relative = PurePosixPath(source["path"].removeprefix("store://"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("file source path rejected")
        target = job.joinpath(*relative.parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(resolve(source["path"]), target)
    archive = content.get("files_archive")
    if archive:
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(archive)), mode="r:gz") as stream:
            for member in stream:
                relative = PurePosixPath(member.name)
                if not member.isfile() or relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("archive member rejected")
                target = job.joinpath(*relative.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with stream.extractfile(member) as data, target.open("wb") as output:
                    shutil.copyfileobj(data, output)


def execute(request: dict, timeout: int) -> dict:
    snippet = request["code"]["code_snippet"]
    if snippet.get("language") != "PYTHON":
        return {"error": "only PYTHON snippets are supported"}
    limit = min(int(request.get("timeout_secs", timeout)), timeout)
    with tempfile.TemporaryDirectory(prefix="tricoder-executor-") as temporary:
        job = Path(temporary)
        try:
            _stage(request, job)
        except (OSError, ValueError, KeyError) as error:
            return {"error": f"staging failed: {error}"}
        (job / "snippet.py").write_text(snippet["snippet"])
        try:
            completed = subprocess.run(
                [sys.executable, "snippet.py"],
                cwd=job,
                capture_output=True,
                text=True,
                timeout=limit,
            )
        except subprocess.TimeoutExpired:
            return {"error": "execution deadline expired"}
        return {
            "output": {
                "process_output": {
                    "exitCode": completed.returncode,
                    "stdout": completed.stdout.splitlines(),
                    "stderr": completed.stderr.splitlines(),
                }
            }
        }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--client-id", default="local")
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("command", choices=("execute-code-jsonl",))
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--max-concurrency", type=int, default=1)
    parser.add_argument("--max-retries", type=int, default=0)
    args = parser.parse_args(argv)
    responses = [
        execute(json.loads(line), args.timeout)
        for line in args.input_jsonl.read_text().splitlines()
        if line.strip()
    ]
    args.output_jsonl.write_text("".join(json.dumps(item) + "\n" for item in responses))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
