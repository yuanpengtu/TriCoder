"""Qwen3-VL loading, language-only Full-FT, LoRA, and FSDP policy."""

from __future__ import annotations

import importlib
import json
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import cast, Mapping

import torch
from torch import nn, Tensor
from torch.distributed import ProcessGroup
from torch.distributed.fsdp import (
    FullyShardedDataParallel,
    MixedPrecision,
    ShardingStrategy,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy


_SUPPORTED_MODEL_IDS = {
    "Qwen/Qwen3-VL-8B-Instruct",
    "DocTron-Hub/VinciCoder-8B",
    "DocTron-Hub/VinciCoder-8B-SFT",
}
_ATTENTION_PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj"}
_MLP_PROJECTIONS = {"gate_proj", "up_proj", "down_proj"}
_SUPPORTED_BLOCK_TYPES = {"Qwen3VLTextDecoderLayer"}


class ModelPolicyError(ValueError):
    """A model architecture or trainable-parameter policy is unsupported."""


@dataclass(frozen=True)
class ParameterPolicyReport:
    method: str
    trainable_parameter_names: tuple[str, ...]
    frozen_parameter_names: tuple[str, ...]
    trainable_parameter_count: int
    frozen_parameter_count: int
    adapted_projection_names: tuple[str, ...]


class LoRALinear(nn.Module):
    """Small explicit LoRA wrapper with caller-specified alpha and dropout."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
            raise ValueError("LoRA rank must be a positive integer")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("LoRA alpha must be positive and finite")
        if not math.isfinite(dropout) or not 0 <= dropout < 1:
            raise ValueError("LoRA dropout must be finite and in [0, 1)")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        reference = base.weight
        self.lora_A = nn.Parameter(reference.new_empty((rank, base.in_features)))
        self.lora_B = nn.Parameter(reference.new_zeros((base.out_features, rank)))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout) if dropout else nn.Identity()
        self.scale = alpha / rank

    def forward(self, value: Tensor) -> Tensor:
        if not self.training:
            # BF16 (base(x) + B(A(x))) is not numerically equivalent to a
            # merged linear: small rounding differences amplify across layers.
            # Match HF export arithmetic for inference without mutating the
            # frozen base or caching weights that could go stale after updates.
            with torch.autocast(device_type=value.device.type, enabled=False):
                weight = (
                    self.base.weight.float()
                    + torch.matmul(self.lora_B.float(), self.lora_A.float())
                    * self.scale
                ).to(self.base.weight.dtype)
            return nn.functional.linear(value, weight, self.base.bias)
        update = nn.functional.linear(
            nn.functional.linear(self.dropout(value), self.lora_A), self.lora_B
        )
        return self.base(value) + update * self.scale


def _language_model(model: nn.Module) -> nn.Module:
    candidates: list[nn.Module] = []
    direct = getattr(model, "language_model", None)
    if isinstance(direct, nn.Module):
        candidates.append(direct)
    inner = getattr(model, "model", None)
    nested = getattr(inner, "language_model", None)
    if isinstance(nested, nn.Module):
        candidates.append(nested)
    unique = {id(candidate): candidate for candidate in candidates}
    if len(unique) != 1:
        raise ModelPolicyError(
            "Qwen-VL model must expose exactly one supported language_model module"
        )
    return next(iter(unique.values()))


def _output_head(model: nn.Module) -> nn.Module:
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    head = get_output_embeddings() if callable(get_output_embeddings) else None
    if not isinstance(head, nn.Module):
        head = getattr(model, "lm_head", None)
    if not isinstance(head, nn.Module):
        raise ModelPolicyError("Qwen-VL model does not expose its language output head")
    return head


def _replace_linear(parent: nn.Module, name: str, replacement: nn.Module) -> None:
    if isinstance(parent, (nn.Sequential, nn.ModuleList)):
        parent[int(name)] = replacement
    else:
        setattr(parent, name, replacement)


def apply_trainable_parameter_policy(
    model: nn.Module,
    *,
    method: str,
    lora_rank: int | None = None,
    lora_alpha: float | None = None,
    lora_dropout: float | None = None,
) -> ParameterPolicyReport:
    """Freeze vision/projector unconditionally; train only language weights."""
    if method not in {"full", "lora"}:
        raise ModelPolicyError("training method must be full or lora")
    language_model = _language_model(model)
    output_head = _output_head(model)
    all_parameters = tuple(model.named_parameters())
    if not all_parameters:
        raise ModelPolicyError("model has no parameters")
    for _, parameter in all_parameters:
        parameter.requires_grad_(False)

    adapted_names: list[str] = []
    if method == "full":
        trainable_ids = {
            id(parameter)
            for module in (language_model, output_head)
            for parameter in module.parameters()
        }
        for _, parameter in all_parameters:
            if id(parameter) in trainable_ids:
                parameter.requires_grad_(True)
    else:
        if lora_rank != 64:
            raise ModelPolicyError("the required LoRA rank is exactly 64")
        if lora_alpha is None or lora_dropout is None:
            raise ModelPolicyError(
                "LoRA alpha and dropout must be explicit resolved configuration values"
            )
        module_paths = [
            (path, module)
            for path, module in language_model.named_modules()
            if path
            and path.rpartition(".")[2] in (_ATTENTION_PROJECTIONS | _MLP_PROJECTIONS)
        ]
        found_attention: set[str] = set()
        found_mlp: set[str] = set()
        replacements: list[tuple[nn.Module, str, LoRALinear, str]] = []
        for path, module in module_paths:
            leaf = path.rpartition(".")[2]
            if not isinstance(module, nn.Linear):
                raise ModelPolicyError(
                    f"supported LoRA target {path} is not a Linear module"
                )
            parent_path, _, child_name = path.rpartition(".")
            parent = (
                language_model.get_submodule(parent_path)
                if parent_path
                else language_model
            )
            replacements.append(
                (
                    parent,
                    child_name,
                    LoRALinear(
                        module,
                        rank=cast(int, lora_rank),
                        alpha=lora_alpha,
                        dropout=lora_dropout,
                    ),
                    path,
                )
            )
            (found_attention if leaf in _ATTENTION_PROJECTIONS else found_mlp).add(leaf)
        if not found_attention or not found_mlp:
            raise ModelPolicyError(
                "Qwen-VL language model lacks supported attention or MLP LoRA targets"
            )
        for parent, child_name, replacement, path in replacements:
            _replace_linear(parent, child_name, replacement)
            adapted_names.append(path)

    named_after = tuple(model.named_parameters())
    trainable_names = tuple(
        name for name, parameter in named_after if parameter.requires_grad
    )
    frozen_names = tuple(
        name for name, parameter in named_after if not parameter.requires_grad
    )
    if not trainable_names:
        raise ModelPolicyError("parameter policy produced no trainable parameters")
    if method == "full":
        bad = [
            name
            for name in trainable_names
            if not (
                "language_model." in name
                or name.startswith("language_model.")
                or name.startswith("lm_head.")
            )
        ]
        if bad:
            raise ModelPolicyError(
                "Full FT enabled parameters outside the language model/output head: "
                + ", ".join(bad[:8])
            )
    elif any(
        not (name.endswith("lora_A") or name.endswith("lora_B"))
        for name in trainable_names
    ):
        raise ModelPolicyError(
            "LoRA policy left a base/vision/projector parameter trainable"
        )

    return ParameterPolicyReport(
        method=method,
        trainable_parameter_names=trainable_names,
        frozen_parameter_names=frozen_names,
        trainable_parameter_count=sum(
            parameter.numel() for _, parameter in named_after if parameter.requires_grad
        ),
        frozen_parameter_count=sum(
            parameter.numel()
            for _, parameter in named_after
            if not parameter.requires_grad
        ),
        adapted_projection_names=tuple(adapted_names),
    )


def merge_lora_state_dict(
    model: nn.Module, state_dict: Mapping[str, Tensor]
) -> dict[str, Tensor]:
    """Merge this module's explicit LoRA wrappers into HF-compatible linear keys."""
    merged = dict(state_dict)
    adapters = [
        (path, module)
        for path, module in model.named_modules()
        if path and isinstance(module, LoRALinear)
    ]
    for module_path, module in adapters:
        # FULL_STATE_DICT strips FSDP wrapper components, while named_modules()
        # on the live model still includes nested decoder wrappers.
        module_path = ".".join(
            part for part in module_path.split(".") if part != "_fsdp_wrapped_module"
        )
        base_weight_key = f"{module_path}.base.weight"
        lora_a_key = f"{module_path}.lora_A"
        lora_b_key = f"{module_path}.lora_B"
        weight_key = f"{module_path}.weight"
        if any(key not in merged for key in (base_weight_key, lora_a_key, lora_b_key)):
            raise ModelPolicyError(
                f"full state dict is missing LoRA tensors for {module_path}"
            )
        base_weight = merged[base_weight_key]
        lora_a = merged[lora_a_key]
        lora_b = merged[lora_b_key]
        if (
            base_weight.ndim != 2
            or lora_a.ndim != 2
            or lora_b.ndim != 2
            or lora_a.shape[1] != base_weight.shape[1]
            or lora_b.shape[0] != base_weight.shape[0]
            or lora_b.shape[1] != lora_a.shape[0]
        ):
            raise ModelPolicyError(
                f"LoRA tensor shapes are incompatible for {module_path}"
            )
        update = torch.matmul(lora_b.float(), lora_a.float()) * module.scale
        merged[weight_key] = (base_weight.float() + update).to(base_weight.dtype)
        del merged[base_weight_key]
        del merged[lora_a_key]
        del merged[lora_b_key]
        base_bias_key = f"{module_path}.base.bias"
        if base_bias_key in merged:
            merged[f"{module_path}.bias"] = merged.pop(base_bias_key)
    if any(".lora_A" in key or ".lora_B" in key or ".base." in key for key in merged):
        raise ModelPolicyError("merged inference state retains a LoRA wrapper key")
    return merged


def processor_pixel_limits(
    processor_path: Path, max_image_tokens: int | None = None
) -> dict[str, int]:
    """The snapshot's image size limits as explicit min/max pixels. Transformers
    4.57.1's slow Qwen2VLImageProcessor ignores a Fast-style size
    {"shortest_edge", "longest_edge"} and falls back to 3,136-1,003,520 pixels,
    while Qwen3-VL-8B-Instruct and VinciCoder-8B-SFT ship 65,536-16,777,216:
    the 2026-10-12 six-arm runs trained, and their exports evaluated, at <= 1 MP.
    `max_image_tokens` caps max_pixels at that many merged visual tokens, so no
    image exceeds the trainer's frozen image-token limit (4,096 -> 4,194,304 px)."""
    path = processor_path / "preprocessor_config.json"
    if not path.is_file():
        return {}
    config = json.loads(path.read_text())
    size = config.get("size") or {}
    if {"shortest_edge", "longest_edge"} <= size.keys():
        limits = {
            "min_pixels": size["shortest_edge"],
            "max_pixels": size["longest_edge"],
        }
    else:
        limits = {k: config[k] for k in ("min_pixels", "max_pixels") if k in config}
    if max_image_tokens and "max_pixels" in limits:
        unit = (config.get("patch_size", 16) * config.get("merge_size", 2)) ** 2
        limits["max_pixels"] = min(limits["max_pixels"], max_image_tokens * unit)
    return limits


def load_qwen3_vl(
    model_id: str,
    *,
    model_path: Path,
    processor_path: Path,
    model_revision: str,
    processor_revision: str,
    attention_implementation: str,
    parameter_dtype: torch.dtype = torch.bfloat16,
    explicit_pixel_limits: bool = True,
    max_image_tokens: int | None = None,
) -> tuple[nn.Module, object]:
    """Load a supported pinned Qwen3-VL initialization or 8B diagnostic model.

    `parameter_dtype=torch.float32` keeps FP32 master weights under FSDP (which
    still computes in BF16): with BF16 weights, AdamW updates below half a BF16
    ulp (|update| < ~|w|/512, e.g. lr 1e-5 on |w| > ~0.005) are rounded away.
    `explicit_pixel_limits=False` loads the processor as the 2026-10-12 six-arm
    runs did (see processor_pixel_limits); `max_image_tokens` caps the explicit
    limits at the trainer's image-token limit.
    """
    if model_id not in _SUPPORTED_MODEL_IDS:
        raise ValueError(f"unsupported Qwen3-VL initialization: {model_id}")
    for name, revision in (
        ("model_revision", model_revision),
        ("processor_revision", processor_revision),
    ):
        if len(revision) != 40 or any(
            char not in "0123456789abcdef" for char in revision
        ):
            raise ValueError(f"{name} must be a pinned lowercase commit SHA-1")
    if not attention_implementation or not attention_implementation.strip():
        raise ValueError("attention implementation must be explicitly configured")
    if (
        not model_path.is_absolute()
        or model_path.is_symlink()
        or not model_path.is_dir()
    ):
        raise ValueError("Qwen model path must be an absolute local snapshot directory")
    if (
        not processor_path.is_absolute()
        or processor_path.is_symlink()
        or not processor_path.is_dir()
    ):
        raise ValueError(
            "Qwen processor path must be an absolute local snapshot directory"
        )

    transformers = importlib.import_module("transformers")
    model_factory = getattr(transformers, "AutoModelForImageTextToText", None)
    processor_factory = getattr(transformers, "AutoProcessor", None)
    if model_factory is None or processor_factory is None:
        raise RuntimeError(
            "pinned Transformers runtime lacks Qwen3-VL AutoModelForImageTextToText/AutoProcessor"
        )
    loaded = model_factory.from_pretrained(
        str(model_path),
        revision=model_revision,
        torch_dtype=parameter_dtype,
        attn_implementation=attention_implementation,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        output_loading_info=True,
    )
    if not isinstance(loaded, tuple) or len(loaded) != 2:
        raise ModelPolicyError(
            "model loader did not return checkpoint loading diagnostics"
        )
    model, loading_info = loaded
    if not isinstance(loading_info, Mapping) or any(
        loading_info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ModelPolicyError(
            "pretrained checkpoint did not load completely; random/missing tensors are prohibited"
        )
    limits = (
        processor_pixel_limits(processor_path, max_image_tokens)
        if explicit_pixel_limits
        else {}
    )
    processor = processor_factory.from_pretrained(
        str(processor_path),
        revision=processor_revision,
        local_files_only=True,
        trust_remote_code=False,
        # Freeze the image-processing implementation; HF's default may switch
        # slow -> fast on reload and change pixels despite identical files.
        use_fast=False,
        **limits,
    )
    image_processor = getattr(processor, "image_processor", None)
    if limits and image_processor is not None:  # exports save matching limits
        image_processor.size = {
            "shortest_edge": limits["min_pixels"],
            "longest_edge": limits["max_pixels"],
        }
    if not isinstance(model, nn.Module):
        raise TypeError("Transformers loader did not return a PyTorch module")
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    if model_type not in {"qwen3_vl", "qwen3_vl_moe"}:
        raise ModelPolicyError(
            f"resolved model architecture is not supported Qwen3-VL: {model_type!r}"
        )
    return model, processor


def wrap_qwen3_vl_fsdp(
    model: nn.Module,
    *,
    process_group: ProcessGroup | None = None,
) -> FullyShardedDataParallel:
    """Full-shard text transformer blocks; reject unknown layer topologies."""
    if not torch.distributed.is_initialized():
        raise RuntimeError("FSDP requires an initialized distributed process group")
    block_types = {
        type(module)
        for module in model.modules()
        if type(module).__name__ in _SUPPORTED_BLOCK_TYPES
    }
    if not block_types:
        raise ModelPolicyError(
            "no supported Qwen3-VL text decoder blocks found for FSDP wrapping"
        )
    auto_wrap_policy = partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls=block_types,
    )
    return FullyShardedDataParallel(
        model,
        process_group=process_group,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            # Qwen rotary buffers are constructed in FP32. Casting them on the
            # first forward loses precision and changes the fresh/resume schema.
            buffer_dtype=None,
        ),
        device_id=torch.cuda.current_device(),
        use_orig_params=True,
        limit_all_gathers=True,
    )
