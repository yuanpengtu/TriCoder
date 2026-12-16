"""Generate 3D programs with the official image-to-3D protocol (exploratory runner).

python gen.py --model DIR --items items.json --out responses.json --gpus 4
items.json: [{"case", "system", "parts": [["text", str] | ["image_b64", str], ...]}].
Sampling as tricoder.eval.threedcb (T 0.7, max 16384 tokens, seed 1000*base+attempt),
resampling up to 3 times while the response does not parse (inputs.strip_code_fence).
"""
import argparse
import ast
import base64
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from testtime3d.paths import EVALUATOR  # noqa: E402

sys.path.insert(0, str(EVALUATOR / "core"))
import inputs  # noqa: E402  (official evaluator core/inputs.py)
from tricoder.eval.run_eval import generate  # noqa: E402

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--items", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gpus", type=int, default=4)
    p.add_argument("--seed-base", type=int, default=0)
    p.add_argument("--scratch", default=str(Path(tempfile.gettempdir()) / "gen_scratch"))
    args = p.parse_args()
    raw = json.loads(Path(args.items).read_text())
    items = []
    for it in raw:
        parts = [("text", v) if k == "text" else ("image", base64.b64decode(v)) for k, v in it["parts"]]
        items.append({"case": it["case"], "system": it["system"], "parts": parts})
    Path(args.scratch).mkdir(parents=True, exist_ok=True)
    programs, responses, pending = {}, {it["case"]: [] for it in items}, items
    for attempt in range(4):
        sampling = {"temperature": 0.7, "max_tokens": 16384, "seed": 1000 * args.seed_base + attempt}
        batch = [{**it, "index": i} for i, it in enumerate(pending)]
        texts = generate(Path(args.model), batch, sampling, args.gpus, Path(args.scratch), None)
        retry = []
        for it, text in zip(pending, texts):
            responses[it["case"]].append(text)
            try:
                cand = inputs.strip_code_fence(text)
                ast.parse(cand)
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                retry.append(it)
                continue
            programs[it["case"]] = cand
        pending = retry
        print(json.dumps({"attempt": attempt, "parsed": len(programs), "pending": len(pending)}), flush=True)
        if not pending:
            break
    Path(args.out).write_text(json.dumps({"programs": programs, "responses": responses}))


if __name__ == "__main__":  # vLLM workers are spawned and re-import this module
    main()
