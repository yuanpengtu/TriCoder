"""Run clay_render.py over a job list in N parallel Blender processes."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))  # repository root
import json, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from testtime3d.paths import BLENDER  # noqa: E402
BL = str(BLENDER)
HERE = Path(__file__).resolve().parent

def run(jobs, n=8):
    jobs = [j for j in jobs if not Path(j["out"]).exists()]
    chunks = [jobs[i::n] for i in range(n) if jobs[i::n]]
    def go(ch):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(ch, f)
        subprocess.run([BL, "-b", "--factory-startup", "-noaudio", "-t", "2", "--python", str(HERE / "clay_render.py"), "--", f.name],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3600)
    with ThreadPoolExecutor(len(chunks) or 1) as p:
        list(p.map(go, chunks))

if __name__ == "__main__":
    run(json.load(open(sys.argv[1])))
