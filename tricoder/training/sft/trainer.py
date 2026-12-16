"""Token-normalized optimizer updates for injected model/distributed adapters."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Callable, Iterable, Mapping, Protocol, Sequence

import torch
from tricoder.data.schema import Split, Task
from tricoder.training.sft.batches import IGNORE_INDEX, TrainingBatch
from torch import nn, Tensor
from torch.distributed.fsdp import FullyShardedDataParallel
from torch.nn import functional as functional
from torch.optim import Optimizer


class TrainingAdapter(Protocol):
    """Minimal backend seam; distributed adapters average gradients across ranks."""

    model: nn.Module
    optimizer: Optimizer
    world_size: int

    def forward(self, batch: TrainingBatch) -> Tensor:
        """Return unnormalized causal-LM logits with shape [batch, sequence, vocab]."""

    def all_reduce_sum_int(self, value: int) -> int:
        """Sum a local integer across ranks; identity for one CPU process."""

    def all_reduce_sum_float(self, value: float) -> float:
        """Sum a local metric across ranks; identity for one CPU process."""

    def clip_grad_norm(self, maximum_norm: float) -> Tensor:
        """Clip replicated or sharded gradients with backend-correct semantics."""


@dataclass
class TorchBatchAdapter:
    """Small PyTorch adapter; multimodal backends may inject a batch-aware forward."""

    model: nn.Module
    optimizer: Optimizer
    device: torch.device | str = "cpu"
    world_size: int = 1
    forward_fn: Callable[[nn.Module, TrainingBatch], Tensor] | None = None
    reduce_int_fn: Callable[[int], int] | None = None
    reduce_float_fn: Callable[[float], float] | None = None
    autocast_dtype: torch.dtype | None = None

    def __post_init__(self) -> None:
        self.device = torch.device(self.device)
        if (
            isinstance(self.world_size, bool)
            or not isinstance(self.world_size, int)
            or self.world_size <= 0
        ):
            raise ValueError("world_size must be a positive integer")

    def forward(self, batch: TrainingBatch) -> Tensor:
        device = torch.device(self.device)
        if self.forward_fn is not None:
            return self.forward_fn(self.model, batch)
        input_ids = torch.tensor(batch.input_ids, dtype=torch.long, device=device)
        attention_mask = torch.tensor(
            batch.attention_mask, dtype=torch.long, device=device
        )
        model_inputs: dict[str, object] = {}
        for key, value in batch.model_inputs.items():
            if not isinstance(value, Tensor):
                raise TypeError(f"model input {key!r} must be a tensor")
            model_inputs[key] = value.to(device)
        autocast = (
            torch.autocast(device_type=device.type, dtype=self.autocast_dtype)
            if self.autocast_dtype is not None
            else torch.autocast(device_type=device.type, enabled=False)
        )
        with autocast:
            output = self.model(
                input_ids=input_ids, attention_mask=attention_mask, **model_inputs
            )
        logits = (
            output if isinstance(output, Tensor) else getattr(output, "logits", None)
        )
        if not isinstance(logits, Tensor):
            raise TypeError("causal-LM model must return logits as a Tensor")
        return logits

    def all_reduce_sum_int(self, value: int) -> int:
        return value if self.reduce_int_fn is None else self.reduce_int_fn(value)

    def all_reduce_sum_float(self, value: float) -> float:
        return value if self.reduce_float_fn is None else self.reduce_float_fn(value)

    def clip_grad_norm(self, maximum_norm: float) -> Tensor:
        fsdp_clip = getattr(self.model, "clip_grad_norm_", None)
        if callable(fsdp_clip):
            result = fsdp_clip(maximum_norm)
            if not isinstance(result, Tensor):
                raise TypeError("FSDP clip_grad_norm_ must return a tensor")
            return result
        parameters = [
            parameter
            for parameter in self.model.parameters()
            if parameter.requires_grad and parameter.grad is not None
        ]
        return torch.nn.utils.clip_grad_norm_(
            parameters, maximum_norm, error_if_nonfinite=True
        )


@dataclass(frozen=True)
class RunCounters:
    optimizer_step: int = 0
    total_tokens: int = 0
    input_text_tokens: int = 0
    visual_tokens: int = 0
    output_text_tokens: int = 0
    supervised_output_tokens: int = 0
    supervised_output_tokens_by_task: Mapping[str, int] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        for name in (
            "optimizer_step",
            "total_tokens",
            "input_text_tokens",
            "visual_tokens",
            "output_text_tokens",
            "supervised_output_tokens",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.total_tokens != (
            self.input_text_tokens + self.visual_tokens + self.output_text_tokens
        ):
            raise ValueError("total token counters do not reconcile")
        if self.supervised_output_tokens > self.output_text_tokens:
            raise ValueError("supervised output tokens exceed output text tokens")
        if not isinstance(self.supervised_output_tokens_by_task, Mapping):
            raise ValueError("per-task supervised-token counters must be a mapping")
        task_counts: dict[str, int] = {}
        for task, count in self.supervised_output_tokens_by_task.items():
            if not isinstance(task, str) or not task.strip():
                raise ValueError(
                    "per-task supervised-token keys must be non-empty strings"
                )
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(
                    "per-task supervised-token counts must be non-negative integers"
                )
            task_counts[task] = count
        if sum(task_counts.values()) != self.supervised_output_tokens:
            raise ValueError("per-task supervised-token counters do not reconcile")
        object.__setattr__(
            self, "supervised_output_tokens_by_task", MappingProxyType(task_counts)
        )


@dataclass(frozen=True)
class UpdateResult:
    optimizer_step: int
    total_tokens: int
    supervised_output_tokens: int
    loss_sum: float
    token_normalized_loss: float
    gradient_norm: float
    budget_overshoot_tokens: int


@dataclass(frozen=True)
class TrainingSummary:
    counters: RunCounters
    updates: tuple[UpdateResult, ...]
    target_total_tokens: int
    strict_total_token_cap: int | None

    @property
    def reached_target(self) -> bool:
        return self.counters.total_tokens >= self.target_total_tokens


class DeadlineExceeded(TimeoutError):
    def __init__(
        self,
        phase: str,
        *,
        completed_counters: RunCounters | None = None,
        completed_update: UpdateResult | None = None,
        completed_updates: tuple[UpdateResult, ...] = (),
    ) -> None:
        self.phase = phase
        self.completed_counters = completed_counters
        self.completed_update = completed_update
        self.completed_updates = completed_updates
        super().__init__(f"training deadline exceeded during {phase}")


@dataclass(frozen=True)
class DeadlineGuard:
    deadline_at: float
    clock: Callable[[], float] = time.monotonic
    on_deadline: Callable[[str], None] | None = None

    def check(self, phase: str) -> None:
        if self.clock() >= self.deadline_at:
            if self.on_deadline is not None:
                self.on_deadline(phase)
            raise DeadlineExceeded(phase)

    def run_phase(self, phase: str, operation: Callable[[], object]) -> object:
        self.check(f"before {phase}")
        result = operation()
        self.check(phase)
        return result


class TokenBudgetExceeded(RuntimeError):
    def __init__(
        self,
        counters: RunCounters,
        planned_update_tokens: int,
        strict_cap_tokens: int,
    ) -> None:
        self.counters = counters
        self.planned_update_tokens = planned_update_tokens
        self.strict_cap_tokens = strict_cap_tokens
        super().__init__(
            "planned complete optimizer update would exceed strict token cap "
            f"({counters.total_tokens}+{planned_update_tokens}>{strict_cap_tokens})"
        )


class TrainingDataExhausted(RuntimeError):
    def __init__(self, counters: RunCounters) -> None:
        self.counters = counters
        super().__init__("training update stream ended before the token target")


def ddp_token_normalized_loss(
    local_loss_sum: Tensor, *, global_supervised_tokens: int, world_size: int
) -> Tensor:
    """Scale local loss sums so DDP's rank-mean equals one global token mean."""
    if global_supervised_tokens <= 0:
        raise ValueError("global supervised-token denominator must be positive")
    if (
        isinstance(world_size, bool)
        or not isinstance(world_size, int)
        or world_size <= 0
    ):
        raise ValueError("world_size must be a positive integer")
    return local_loss_sum * (float(world_size) / float(global_supervised_tokens))


def _local_supervised_tokens(batch: TrainingBatch) -> int:
    actual = sum(
        1 for row in batch.labels for label in row[1:] if label != IGNORE_INDEX
    )
    if actual != batch.token_counts.supervised_output:
        raise ValueError("batch labels differ from its supervised-token inventory")
    return actual


def _reduced_nonnegative_int(adapter: TrainingAdapter, value: int, name: str) -> int:
    reduced = adapter.all_reduce_sum_int(value)
    if isinstance(reduced, bool) or not isinstance(reduced, int) or reduced < 0:
        raise ValueError(f"global {name} must be a non-negative integer")
    return reduced


def _require_all_ranks(
    adapter: TrainingAdapter, local_condition: bool, name: str
) -> None:
    accepted = _reduced_nonnegative_int(
        adapter, int(local_condition), f"{name} valid-rank count"
    )
    if accepted != adapter.world_size:
        raise ValueError(f"{name} failed on at least one distributed rank")


def _all_finite_gradients(model: nn.Module) -> bool:
    for parameter in model.parameters():
        if parameter.grad is not None and not bool(
            torch.isfinite(parameter.grad).all()
        ):
            return False
    return True


def _trainable_gradient_status(model: nn.Module) -> tuple[bool, bool]:
    """Accept ownerless FSDP shards, but require a gradient on every owning rank."""
    owns_trainable_shard = any(
        parameter.requires_grad and parameter.numel() > 0
        for parameter in model.parameters()
    )
    has_gradient = any(
        parameter.requires_grad and parameter.numel() > 0 and parameter.grad is not None
        for parameter in model.parameters()
    )
    empty_fsdp_rank = (
        isinstance(model, FullyShardedDataParallel) and not owns_trainable_shard
    )
    return has_gradient or empty_fsdp_rank, has_gradient


def _global_task_supervision(
    adapter: TrainingAdapter, batches: Sequence[TrainingBatch]
) -> dict[str, int]:
    local: dict[Task, int] = {}
    for batch in batches:
        for task, counts in batch.token_counts_by_task.items():
            local[task] = local.get(task, 0) + counts.supervised_output
    return {
        task.value: _reduced_nonnegative_int(
            adapter, local.get(task, 0), f"{task.value} supervised-token count"
        )
        for task in Task
        if local.get(task, 0) > 0 or adapter.world_size > 1
    }


def run_optimizer_update(
    adapter: TrainingAdapter,
    microbatches: Sequence[TrainingBatch],
    counters: RunCounters,
    *,
    strict_total_token_cap: int | None = None,
    expected_global_total_tokens: int | None = None,
    max_gradient_norm: float = 1.0,
    deadline: DeadlineGuard | None = None,
) -> tuple[UpdateResult, RunCounters]:
    """Perform one complete, globally supervised-token-normalized optimizer step."""
    if not microbatches:
        raise ValueError("an optimizer update requires at least one microbatch")
    if (
        isinstance(adapter.world_size, bool)
        or not isinstance(adapter.world_size, int)
        or adapter.world_size <= 0
    ):
        raise ValueError("adapter world_size must be a positive integer")
    if any(batch.split is not Split.TRAIN for batch in microbatches):
        raise ValueError("optimizer updates may consume train split only")
    if (
        isinstance(max_gradient_norm, bool)
        or not isinstance(max_gradient_norm, (int, float))
        or not math.isfinite(max_gradient_norm)
        or max_gradient_norm <= 0
    ):
        raise ValueError("max_gradient_norm must be positive and finite")
    if strict_total_token_cap is not None and (
        isinstance(strict_total_token_cap, bool)
        or not isinstance(strict_total_token_cap, int)
        or strict_total_token_cap <= 0
    ):
        raise ValueError("strict_total_token_cap must be a positive integer")
    if expected_global_total_tokens is not None and (
        isinstance(expected_global_total_tokens, bool)
        or not isinstance(expected_global_total_tokens, int)
        or expected_global_total_tokens <= 0
    ):
        raise ValueError("expected_global_total_tokens must be a positive integer")

    local_counts = {
        name: sum(getattr(batch.token_counts, name) for batch in microbatches)
        for name in ("input_text", "visual", "output_text", "supervised_output")
    }
    local_total_tokens = sum(batch.token_counts.total for batch in microbatches)
    local_inventory_valid = True
    try:
        for batch in microbatches:
            _local_supervised_tokens(batch)
    except ValueError:
        local_inventory_valid = False
    _require_all_ranks(adapter, local_inventory_valid, "batch token/label inventory")
    global_counts = {
        name: _reduced_nonnegative_int(adapter, value, f"{name} token count")
        for name, value in local_counts.items()
    }
    global_total_tokens = _reduced_nonnegative_int(
        adapter, local_total_tokens, "total-token count"
    )
    global_supervised = global_counts["supervised_output"]
    if global_total_tokens != sum(
        global_counts[name] for name in ("input_text", "visual", "output_text")
    ):
        raise ValueError("global token counters do not reconcile")
    if (
        expected_global_total_tokens is not None
        and global_total_tokens != expected_global_total_tokens
    ):
        raise ValueError(
            "planned global token count differs from materialized microbatches"
        )
    if global_total_tokens <= 0 or global_supervised <= 0:
        raise ValueError(
            "optimizer update requires positive input and supervised tokens"
        )
    if (
        strict_total_token_cap is not None
        and counters.total_tokens + global_total_tokens > strict_total_token_cap
    ):
        raise TokenBudgetExceeded(counters, global_total_tokens, strict_total_token_cap)

    adapter.optimizer.zero_grad(set_to_none=True)
    local_loss_sum = 0.0
    optimizer_commit_deadline_expired = False
    try:
        for batch in microbatches:
            if deadline is not None:
                deadline.check("before model forward")
            if deadline is None:
                logits = adapter.forward(batch)
            else:
                logits = deadline.run_phase(
                    "model forward",
                    lambda current_batch=batch: adapter.forward(current_batch),
                )
            logits_valid = (
                isinstance(logits, Tensor)
                and logits.ndim == 3
                and tuple(logits.shape[:2])
                == (len(batch.input_ids), len(batch.input_ids[0]))
                and logits.shape[1] >= 2
            )
            _require_all_ranks(adapter, logits_valid, "model logits shape")
            if not isinstance(logits, Tensor):
                raise ValueError("adapter logits must be a Tensor")
            labels = torch.tensor(batch.labels, dtype=torch.long, device=logits.device)
            shifted_logits = logits[:, :-1, :].contiguous().view(-1, logits.shape[-1])
            shifted_labels = labels[:, 1:].contiguous().view(-1)
            loss_sum = functional.cross_entropy(
                shifted_logits,
                shifted_labels,
                ignore_index=IGNORE_INDEX,
                reduction="sum",
            )
            finite_loss_ranks = _reduced_nonnegative_int(
                adapter,
                int(bool(torch.isfinite(loss_sum))),
                "finite-loss rank count",
            )
            if finite_loss_ranks != adapter.world_size:
                raise FloatingPointError(
                    "non-finite loss; optimizer update was not committed"
                )
            scaled_loss = ddp_token_normalized_loss(
                loss_sum,
                global_supervised_tokens=global_supervised,
                world_size=adapter.world_size,
            )
            if deadline is not None:
                deadline.check("before backward")
            scaled_loss.backward()
            local_loss_sum += float(loss_sum.detach().cpu())

        finite_gradient_ranks = _reduced_nonnegative_int(
            adapter,
            int(_all_finite_gradients(adapter.model)),
            "finite-gradient rank count",
        )
        if finite_gradient_ranks != adapter.world_size:
            raise FloatingPointError(
                "non-finite gradient; optimizer update was not committed"
            )
        local_gradient_valid, has_trainable_gradient = _trainable_gradient_status(
            adapter.model
        )
        _require_all_ranks(
            adapter, local_gradient_valid, "trainable parameter gradient"
        )
        gradient_owners = _reduced_nonnegative_int(
            adapter, int(has_trainable_gradient), "trainable-gradient owner count"
        )
        if not 0 < gradient_owners <= adapter.world_size:
            raise ValueError("optimizer update has no valid trainable-gradient owner")
        if deadline is not None:
            deadline.check("before gradient clipping")
        gradient_norm_tensor = adapter.clip_grad_norm(max_gradient_norm)
        gradient_norm = float(gradient_norm_tensor.detach().cpu())
        finite_norm_ranks = _reduced_nonnegative_int(
            adapter,
            int(math.isfinite(gradient_norm)),
            "finite-gradient-norm rank count",
        )
        if finite_norm_ranks != adapter.world_size:
            raise FloatingPointError(
                "non-finite gradient norm; optimizer update was not committed"
            )
        global_loss_sum = adapter.all_reduce_sum_float(local_loss_sum)
        if (
            isinstance(global_loss_sum, bool)
            or not isinstance(global_loss_sum, (int, float))
            or not math.isfinite(global_loss_sum)
        ):
            raise FloatingPointError("global loss reduction is not finite")
        global_loss_sum = float(global_loss_sum)
        task_supervision = _global_task_supervision(adapter, microbatches)
        if sum(task_supervision.values()) != global_supervised:
            raise ValueError("global per-task supervised tokens do not reconcile")
        if deadline is not None:
            deadline.check("before optimizer commit")
            adapter.optimizer.step()
            optimizer_commit_deadline_expired = deadline.clock() >= deadline.deadline_at
        else:
            adapter.optimizer.step()
    except BaseException:
        adapter.optimizer.zero_grad(set_to_none=True)
        raise

    new_counters = RunCounters(
        optimizer_step=counters.optimizer_step + 1,
        total_tokens=counters.total_tokens + global_total_tokens,
        input_text_tokens=counters.input_text_tokens + global_counts["input_text"],
        visual_tokens=counters.visual_tokens + global_counts["visual"],
        output_text_tokens=counters.output_text_tokens + global_counts["output_text"],
        supervised_output_tokens=(
            counters.supervised_output_tokens + global_supervised
        ),
        supervised_output_tokens_by_task=MappingProxyType(
            {
                **counters.supervised_output_tokens_by_task,
                **{
                    task: counters.supervised_output_tokens_by_task.get(task, 0) + count
                    for task, count in task_supervision.items()
                },
            }
        ),
    )
    overshoot = (
        max(0, new_counters.total_tokens - strict_total_token_cap)
        if strict_total_token_cap is not None
        else 0
    )
    result = UpdateResult(
        optimizer_step=new_counters.optimizer_step,
        total_tokens=global_total_tokens,
        supervised_output_tokens=global_supervised,
        loss_sum=global_loss_sum,
        token_normalized_loss=global_loss_sum / global_supervised,
        gradient_norm=gradient_norm,
        budget_overshoot_tokens=overshoot,
    )
    if optimizer_commit_deadline_expired and deadline is not None:
        try:
            deadline.check("optimizer commit")
        except DeadlineExceeded as error:
            error.completed_counters = new_counters
            error.completed_update = result
            raise
    return result, new_counters


def train_to_token_budget(
    adapter: TrainingAdapter,
    update_stream: Iterable[Sequence[TrainingBatch]],
    *,
    target_total_tokens: int,
    initial_counters: RunCounters | None = None,
    strict_total_token_cap: int | None = None,
    deadline: DeadlineGuard | None = None,
) -> TrainingSummary:
    """Stop only after a complete update first reaches the full-run token target."""
    if (
        isinstance(target_total_tokens, bool)
        or not isinstance(target_total_tokens, int)
        or target_total_tokens <= 0
    ):
        raise ValueError("target_total_tokens must be a positive integer")
    if strict_total_token_cap is not None and (
        isinstance(strict_total_token_cap, bool)
        or not isinstance(strict_total_token_cap, int)
        or strict_total_token_cap <= 0
    ):
        raise ValueError("strict_total_token_cap must be a positive integer")
    counters = initial_counters or RunCounters()
    results: list[UpdateResult] = []
    if counters.total_tokens >= target_total_tokens:
        return TrainingSummary(
            counters, (), target_total_tokens, strict_total_token_cap
        )
    for microbatches in update_stream:
        try:
            if deadline is not None:
                deadline.check("before optimizer update")
            result, counters = run_optimizer_update(
                adapter,
                microbatches,
                counters,
                strict_total_token_cap=strict_total_token_cap,
                deadline=deadline,
            )
        except TokenBudgetExceeded as error:
            error.counters = counters
            raise
        except DeadlineExceeded as error:
            if error.completed_counters is None:
                error.completed_counters = counters
            if error.completed_update is not None:
                results.append(error.completed_update)
            error.completed_updates = tuple(results)
            raise
        results.append(result)
        if counters.total_tokens >= target_total_tokens:
            results[-1] = replace(
                result,
                budget_overshoot_tokens=counters.total_tokens - target_total_tokens,
            )
            return TrainingSummary(
                counters,
                tuple(results),
                target_total_tokens,
                strict_total_token_cap,
            )
    raise TrainingDataExhausted(counters)
