"""Per-task rollout sampling for stage 2.

Prompts that the reward routes to FigCodeBench (R, and LaTeX and Python in
FigCodeBench's wording) and 3D prompts sample at SFT-orig's own generation config (temperature 0.7,
top-p 0.8, top-k 20). Every other prompt keeps the ViRL recipe (temperature
1.0). Reason: at temperature 1.0, SFT-orig's samples ran in 9.8% of R and 16.5% of
TikZ cases, at its own config in 39.8% and 64.0% (50 problems, 8 samples
each); on the 212 3D validation targets (one sample, no retries) 33.5% of
text-to-3D and 18.9% of image-to-3D programs ran, against 77.4% and 87.7%.

Enabled by VINCICODER_ROLLOUT_TASK_SAMPLING=1. install() replaces
vLLMRollout.generate_sequences in the rollout worker process. Greedy decoding
(validation) is left unchanged.
"""

from __future__ import annotations

import functools
import os
import re

FCB_SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
# Both 3DCode SFT system prompts (text and image) open with this sentence.
THREE_D_PROMPT = re.compile(r"You are a procedural 3D modeling expert\.")
_INSTALLED = False


def enabled() -> bool:
    return os.environ.get("VINCICODER_ROLLOUT_TASK_SAMPLING") == "1"


def figcodebench_prompt(text: str) -> bool:
    """The reward's own routing (single source of truth)."""
    from tricoder.rewards.reward import (
        FCB_LATEX_PROMPT,
        FCB_PYTHON_PROMPT,
        R_PROMPT,
    )

    return any(p.search(text) for p in (R_PROMPT, FCB_LATEX_PROMPT, FCB_PYTHON_PROMPT))


def cooled(text: str) -> bool:
    return figcodebench_prompt(text) or bool(THREE_D_PROMPT.search(text))


def per_prompt(base, texts: list[str]):
    """`base` for every prompt, FCB_SAMPLING for FigCodeBench and 3D prompts."""
    if not base.temperature or not any(map(cooled, texts)):
        return base
    low = base.clone()
    for key, value in FCB_SAMPLING.items():
        setattr(low, key, value)
    return [low if cooled(text) else base for text in texts]


def install() -> None:
    """Idempotent; a no-op unless enabled()."""
    global _INSTALLED
    if _INSTALLED or not enabled():
        return
    from verl.workers.rollout import vllm_rollout_spmd

    rollout = vllm_rollout_spmd.vLLMRollout
    original = rollout.generate_sequences

    @functools.wraps(original)
    def generate_sequences(self, prompts):
        engine = self.inference_engine
        tokenizer = engine.get_tokenizer()
        texts = [
            tokenizer.decode(list(ids))
            for ids in prompts.non_tensor_batch["raw_prompt_ids"]
        ]

        def generate(*args, sampling_params=None, **kwargs):
            return type(engine).generate(
                engine,
                *args,
                sampling_params=per_prompt(sampling_params, texts),
                **kwargs,
            )

        engine.generate = generate
        try:
            return original(self, prompts)
        finally:
            del engine.generate

    rollout.generate_sequences = generate_sequences
    _INSTALLED = True


def worker_class():
    """The research path's actor worker: installs the patch in each worker
    process, then delegates every RPC to one real FSDPWorker (the pattern of
    tricoder.training.evidence.instrumented_worker_classes)."""
    import importlib

    from verl.workers.fsdp_workers import FSDPWorker

    class TaskSamplingWorker(FSDPWorker.__bases__[0]):
        def __init__(self, *args, **kwargs):
            importlib.import_module("tricoder.training.sampling").install()
            module = importlib.import_module("verl.workers.fsdp_workers")
            real = module.FSDPWorker(*args, **kwargs)
            self.__dict__.update(real.__dict__)
            self._sampling_worker = real

    def delegate(name, method):
        @functools.wraps(method)
        def call(self, *args, **kwargs):
            worker = importlib.import_module("verl.workers.fsdp_workers").FSDPWorker
            return getattr(worker, name)(self._sampling_worker, *args, **kwargs)

        return call

    for name in dir(FSDPWorker):
        method = getattr(FSDPWorker, name)
        if callable(method) and hasattr(method, "attrs_3141562937"):
            setattr(TaskSamplingWorker, name, delegate(name, method))
    return TaskSamplingWorker
