"""Plan-only or explicitly gated cluster training entry point."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

from tricoder.training.sft.config import (
    ExecutionBlockedError,
    load_experiment_config,
    render_plan,
)
from tricoder.training.sft.runner import execute_training_matrix, ProductionTrainingError


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/experiments.json"),
        help="tracked planning config (default: configs/experiments.json)",
    )
    parser.add_argument(
        "--run-id",
        choices=("A-full", "A-lora", "B-full", "B-lora", "C-full", "C-lora"),
        help="show one run; by default the complete six-run matrix is shown",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="execute only with a resolved, approval-pinned runtime config on GPU4 or GPU2",
    )
    parser.add_argument(
        "--runtime-config",
        type=Path,
        help="external strict runtime JSON; configs/experiments.json is never runnable",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="resume a selected run from an immutable same-topology checkpoint",
    )
    args = parser.parse_args(argv)

    project_root = _project_root()
    config_path = args.config
    if not config_path.is_absolute():
        config_path = project_root / config_path
    try:
        config = load_experiment_config(config_path, project_root=project_root)
        if args.execute:
            if args.runtime_config is None:
                raise ProductionTrainingError(
                    "--execute requires --runtime-config; the tracked experiment file is plan-only"
                )
            if args.run_id is None and args.resume_from is not None:
                raise ProductionTrainingError("--resume-from requires --run-id")
            runtime_path = args.runtime_config
            if not runtime_path.is_absolute():
                runtime_path = project_root / runtime_path
            resume_path = args.resume_from
            if resume_path is not None and not resume_path.is_absolute():
                resume_path = project_root / resume_path
            outcomes = execute_training_matrix(
                config,
                runtime_config_path=runtime_path,
                run_id=args.run_id,
                resume_from=resume_path,
            )
            import json

            # torchrun invokes this CLI once per rank; only rank zero may emit the
            # terminal result or concurrent JSON documents corrupt the job log.
            if os.environ.get("RANK", "0") == "0":
                sys.stdout.write(
                    json.dumps(
                        {
                            "mode": "production-training",
                            "training_started": True,
                            "preferred_training_accelerator": "NVIDIA 4-GPU host",
                            "supported_training_accelerators": ["GPU4", "GPU2"],
                            "fallback_accelerator": "forbidden",
                            "runs": [outcome.to_dict() for outcome in outcomes],
                        },
                        sort_keys=True,
                        indent=2,
                    )
                    + "\n"
                )
            return 0
        if args.runtime_config is not None or args.resume_from is not None:
            raise ProductionTrainingError(
                "--runtime-config and --resume-from are valid only with --execute"
            )
        rendered = render_plan(config)
        if args.run_id is not None:
            import json

            payload = json.loads(rendered)
            payload["runs"] = [
                run for run in payload["runs"] if run["id"] == args.run_id
            ]
            rendered = json.dumps(payload, sort_keys=True, indent=2) + "\n"
        sys.stdout.write(rendered)
        return 0
    except ExecutionBlockedError as error:
        sys.stderr.write(f"{error}\n")
        return 2
    except (OSError, ValueError, RuntimeError) as error:
        sys.stderr.write(f"training plan rejected: {error}\n")
        return 2
    except Exception as error:
        sys.stderr.write(
            f"training execution failed: {type(error).__name__}: {error}\n"
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
