"""Remote resource selection without scheduler or CUDA side effects.

Two homogeneous single-host resource shapes are supported: hosts with four
GPUs ("gpu4", preferred) and hosts with two GPUs ("gpu2"). Choosing the
smaller shape is an explicit request, never a retry after a model/data/runtime
failure. Accepted CUDA device names come from $TRICODER_ACCELERATOR_DEVICE_NAMES
(comma-separated); when it is unset, any CUDA device is accepted.
"""

import os

REMOTE_RESOURCE_PRIORITY: tuple[str, ...] = ("gpu4", "gpu2")
REMOTE_RESOURCE_ACCELERATORS: dict[str, str] = {
    "gpu4": "GPU4",
    "gpu4_x4": "GPU4",
    "gpu4_x2": "GPU4",
    "gpu2": "GPU2",
    "gpu2_x2": "GPU2",
}
REMOTE_RESOURCE_GPU_COUNTS: dict[str, int] = {
    "gpu4": 4,
    "gpu4_x4": 4,
    "gpu4_x2": 2,
    "gpu2": 2,
    "gpu2_x2": 2,
}
# Exact CUDA inventory names, shared by tensor-free launcher and worker gates.
# An empty tuple accepts every CUDA device name.
def accelerator_device_names() -> tuple[str, ...]:
    raw = os.environ.get("TRICODER_ACCELERATOR_DEVICE_NAMES", "")
    return tuple(name.strip() for name in raw.split(",") if name.strip())


REMOTE_ACCELERATOR_DEVICE_NAMES: dict[str, tuple[str, ...]] = {
    "GPU4": accelerator_device_names(),
    "GPU2": accelerator_device_names(),
}


def resolve_remote_resource_class(
    accelerator: str = "auto", *, world_size: int | None = None
) -> str:
    """Choose a registered homogeneous single-host resource before submission."""
    if not isinstance(accelerator, str):
        raise ValueError("remote accelerator must be auto, GPU4 or GPU2")
    selected = accelerator.casefold()
    if selected not in {"auto", "gpu4", "gpu2"}:
        raise ValueError(
            "remote accelerator must be auto, GPU4 or GPU2"
        )
    if world_size is not None and (
        type(world_size) is not int or world_size not in {2, 4}
    ):
        raise ValueError("remote single-host world size must be two or four")
    if selected == "gpu2":
        if world_size not in {None, 2}:
            raise ValueError(
                "gpu2 is a two-GPU host; no automatic hardware downgrade"
            )
        return "gpu2"
    return "gpu4_x2" if world_size == 2 else "gpu4"


def resolve_remote_topology(
    accelerator: str, *, world_size: int, nnodes: int
) -> dict[str, int | str]:
    """Separate global world size from the GPU count of one homogeneous host."""
    if type(world_size) is not int or world_size not in {2, 4, 8, 16}:
        raise ValueError("remote global world size must be 2, 4, 8 or 16")
    if type(nnodes) is not int or nnodes < 1 or world_size % nnodes:
        raise ValueError("global ranks must divide equally across nodes")
    per_node = world_size // nnodes
    resource = resolve_remote_resource_class(accelerator, world_size=per_node)
    return {
        "resource_class": resource,
        "nnodes": nnodes,
        "world_size": world_size,
        "nproc_per_node": per_node,
    }


def validate_external_ranks(
    environment: dict[str, str], topology: dict[str, int | str]
) -> int:
    """Trust only the documented torchrun environment, never guessed hosts."""
    values = {}
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE"):
        value = environment.get(name, "")
        if not value.isdecimal():
            raise ValueError("external torchrun rank environment missing: " + name)
        values[name] = int(value)
    if (
        values["WORLD_SIZE"] != topology["world_size"]
        or values["LOCAL_WORLD_SIZE"] != topology["nproc_per_node"]
        or values["RANK"] >= values["WORLD_SIZE"]
        or values["LOCAL_RANK"] >= values["LOCAL_WORLD_SIZE"]
        or not environment.get("MASTER_ADDR")
        or not environment.get("MASTER_PORT", "").isdecimal()
    ):
        raise ValueError("external torchrun topology/address differs")
    port = int(environment["MASTER_PORT"])
    if not 1 <= port <= 65535:
        raise ValueError("external torchrun port differs")
    return values["RANK"]
