"""Fail-closed allocation/device validation for the gpu4/gpu2 host shapes."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as distributed
from tricoder.training.sft.resources import (
    REMOTE_ACCELERATOR_DEVICE_NAMES,
    REMOTE_RESOURCE_ACCELERATORS,
    REMOTE_RESOURCE_GPU_COUNTS,
)


class HardwarePolicyError(RuntimeError):
    """The allocation or devices violate the explicit remote hardware policy."""


@dataclass(frozen=True)
class DistributedRuntime:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device
    device_names: tuple[str, ...]
    resource_class: str


def validate_remote_gpu2_allocation(
    resource_class: str,
    device_names: tuple[str, ...],
    *,
    expected_world_size: int,
) -> None:
    """Compatibility API: an explicitly GPU2 request remains GPU2-only."""
    if resource_class != "gpu2":
        raise HardwarePolicyError(
            f"remote accelerator resource class must be gpu2, got {resource_class!r}"
        )
    validate_remote_gpu_allocation(
        resource_class, device_names, expected_world_size=expected_world_size
    )


def validate_remote_gpu_allocation(
    resource_class: str,
    device_names: tuple[str, ...],
    *,
    expected_world_size: int,
) -> None:
    accelerator = REMOTE_RESOURCE_ACCELERATORS.get(resource_class)
    if accelerator is None:
        raise HardwarePolicyError(
            f"unsupported remote allocation resource class: {resource_class!r}"
        )
    if (
        isinstance(expected_world_size, bool)
        or not isinstance(expected_world_size, int)
        or expected_world_size < 2
    ):
        raise HardwarePolicyError("remote world size must be at least two")
    if len(device_names) != expected_world_size:
        raise HardwarePolicyError(
            "runtime device evidence count differs from the requested world size"
        )
    if REMOTE_RESOURCE_GPU_COUNTS[resource_class] != expected_world_size:
        raise HardwarePolicyError(
            "named resource GPU count differs from requested single-host world size"
        )
    allowed_names = {
        allowed.casefold() for allowed in REMOTE_ACCELERATOR_DEVICE_NAMES[accelerator]
    }
    for name in device_names:
        normalized = name.strip().casefold()
        if not normalized:
            raise HardwarePolicyError("remote GPU device name is empty")
        if allowed_names and normalized not in allowed_names:
            raise HardwarePolicyError(f"unrecognized remote GPU device: {name!r}")


def _env_int(environment: dict[str, str], name: str) -> int:
    raw = environment.get(name)
    if raw is None or not raw.isdecimal():
        raise HardwarePolicyError(
            f"distributed environment variable {name} is missing/invalid"
        )
    return int(raw)


def initialize_remote_gpu(
    *,
    expected_world_size: int,
    resource_class: str,
    timeout_seconds: int,
    environment: dict[str, str] | None = None,
) -> DistributedRuntime:
    """Initialize NCCL only after the caller has passed all source/data gates."""
    if resource_class not in REMOTE_RESOURCE_ACCELERATORS:
        raise HardwarePolicyError(
            f"unsupported remote allocation resource class: {resource_class!r}"
        )
    if (
        isinstance(expected_world_size, bool)
        or not isinstance(expected_world_size, int)
        or expected_world_size < 2
    ):
        raise HardwarePolicyError("remote world size must be an integer >= 2")
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, int)
        or timeout_seconds <= 0
    ):
        raise HardwarePolicyError("distributed timeout must be a positive integer")
    env = dict(os.environ) if environment is None else environment
    rank = _env_int(env, "RANK")
    local_rank = _env_int(env, "LOCAL_RANK")
    world_size = _env_int(env, "WORLD_SIZE")
    if world_size != expected_world_size or rank >= world_size:
        raise HardwarePolicyError(
            "launcher world size/rank differs from resolved config"
        )
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise HardwarePolicyError("remote training requires visible CUDA devices")
    if torch.cuda.device_count() != expected_world_size:
        raise HardwarePolicyError(
            "single-host cluster GPU count must equal the configured torchrun world size"
        )
    if local_rank >= torch.cuda.device_count():
        raise HardwarePolicyError("launcher LOCAL_RANK exceeds visible CUDA devices")
    visible_device = local_rank
    torch.cuda.set_device(visible_device)
    local_name = torch.cuda.get_device_name(visible_device)
    if REMOTE_RESOURCE_GPU_COUNTS[resource_class] != expected_world_size:
        raise HardwarePolicyError(
            "named resource GPU count differs from single-host world size"
        )
    validate_remote_gpu_allocation(
        resource_class,
        (local_name,) * expected_world_size,
        expected_world_size=expected_world_size,
    )

    initialized_here = False
    if not distributed.is_initialized():
        distributed.init_process_group(
            backend="nccl",
            init_method="env://",
            world_size=world_size,
            rank=rank,
            timeout=timedelta(seconds=timeout_seconds),
        )
        initialized_here = True
    try:
        if distributed.get_world_size() != expected_world_size:
            raise HardwarePolicyError("initialized process group world size differs")
        names: list[str | None] = [None] * world_size
        distributed.all_gather_object(names, local_name)
        if any(name is None for name in names):
            raise HardwarePolicyError(
                "could not gather runtime GPU evidence from every rank"
            )
        resolved_names = tuple(str(name) for name in names)
        validate_remote_gpu_allocation(
            resource_class,
            resolved_names,
            expected_world_size=expected_world_size,
        )
    except BaseException:
        if initialized_here:
            distributed.destroy_process_group()
        raise
    return DistributedRuntime(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        device=torch.device("cuda", visible_device),
        device_names=resolved_names,
        resource_class=resource_class,
    )


def initialize_remote_gpu2(
    *,
    expected_world_size: int,
    resource_class: str,
    timeout_seconds: int,
    environment: dict[str, str] | None = None,
) -> DistributedRuntime:
    """Compatibility entrypoint preserving the explicit GPU2-only contract."""
    if resource_class != "gpu2":
        raise HardwarePolicyError("remote accelerator resource class must be gpu2")
    return initialize_remote_gpu(
        expected_world_size=expected_world_size,
        resource_class=resource_class,
        timeout_seconds=timeout_seconds,
        environment=environment,
    )
