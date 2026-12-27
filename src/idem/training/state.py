"""Framework-independent resume, epoch-order and early-stopping logic.

The fine-tune script saves checkpoints with an explicit progress record:
``epoch``, ``epoch_completed``, ``batch_in_epoch``, ``global_step``,
``best_fnmr`` and ``stale_epochs``. This module decides where training resumes
without importing torch, so CI can test every resume case.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

CHECKPOINT_VERSION = 2


@dataclass(frozen=True)
class ResumePlan:
    """Where a training run continues from."""

    start_epoch: int
    skip_batches: int
    global_step: int
    best_fnmr: float
    stale_epochs: int
    epoch_loss_sum: float = 0.0
    epoch_loss_count: int = 0
    legacy_checkpoint: bool = False


@dataclass(frozen=True)
class EarlyStopDecision:
    """Result of one validation comparison."""

    improved: bool
    best_fnmr: float
    stale_epochs: int
    should_stop: bool


def _int_field(state: Mapping[str, Any], key: str, default: int) -> int:
    value = state.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"checkpoint field {key!r} must be an integer, got {value!r}")
    return value


def _float_field(state: Mapping[str, Any], key: str, default: float) -> float:
    value = state.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"checkpoint field {key!r} must be a number, got {value!r}")
    number = float(value)
    if math.isnan(number):
        raise ValueError(f"checkpoint field {key!r} must not be NaN")
    return number


def plan_resume(checkpoint: Mapping[str, Any] | None, *, epochs: int) -> ResumePlan:
    """Return the next epoch, skipped batches and training state to restore.

    A checkpoint saved mid-epoch continues in the same epoch after the batches
    already completed. A checkpoint saved at epoch end starts the next epoch.
    Legacy checkpoints without ``checkpoint_version`` contain no batch position
    and are treated as end-of-epoch checkpoints.
    """
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if checkpoint is None:
        return ResumePlan(
            start_epoch=0,
            skip_batches=0,
            global_step=0,
            best_fnmr=float("inf"),
            stale_epochs=0,
        )

    global_step = _int_field(checkpoint, "step", _int_field(checkpoint, "global_step", 0))
    if global_step < 0:
        raise ValueError("checkpoint global_step must not be negative")
    best_fnmr = _float_field(checkpoint, "best_fnmr", float("inf"))
    stale_epochs = _int_field(checkpoint, "stale_epochs", 0)
    if stale_epochs < 0:
        raise ValueError("checkpoint stale_epochs must not be negative")
    epoch = _int_field(checkpoint, "epoch", -1)

    version = checkpoint.get("checkpoint_version")
    if version is None:
        # Old checkpoints only stored the current epoch; preserve the old resume point.
        return ResumePlan(
            start_epoch=epoch + 1,
            skip_batches=0,
            global_step=global_step,
            best_fnmr=best_fnmr,
            stale_epochs=stale_epochs,
            legacy_checkpoint=True,
        )
    if version != CHECKPOINT_VERSION:
        raise ValueError(f"unsupported checkpoint_version {version!r}")

    completed = checkpoint.get("epoch_completed")
    if not isinstance(completed, bool):
        raise ValueError(f"checkpoint field 'epoch_completed' must be a bool, got {completed!r}")
    batch_in_epoch = _int_field(checkpoint, "batch_in_epoch", 0)
    if batch_in_epoch < 0:
        raise ValueError("checkpoint batch_in_epoch must not be negative")
    if epoch < -1:
        raise ValueError("checkpoint epoch must be at least -1")

    if completed:
        return ResumePlan(
            start_epoch=epoch + 1,
            skip_batches=0,
            global_step=global_step,
            best_fnmr=best_fnmr,
            stale_epochs=stale_epochs,
        )
    if epoch < 0:
        raise ValueError("mid-epoch checkpoint must store a non-negative epoch")
    loss_sum = _float_field(checkpoint, "epoch_loss_sum", 0.0)
    loss_count = _int_field(checkpoint, "epoch_loss_count", 0)
    if loss_count < 0:
        raise ValueError("checkpoint epoch_loss_count must not be negative")
    return ResumePlan(
        start_epoch=epoch,
        skip_batches=batch_in_epoch,
        global_step=global_step,
        best_fnmr=best_fnmr,
        stale_epochs=stale_epochs,
        epoch_loss_sum=loss_sum,
        epoch_loss_count=loss_count,
    )


def batches_per_epoch(num_samples: int, batch_size: int) -> int:
    """Number of full batches in one epoch when the last partial batch is dropped."""
    if num_samples <= 0:
        raise ValueError("num_samples must be positive")
    if batch_size < 2:
        raise ValueError("batch_size must be at least 2")
    batches = num_samples // batch_size
    if batches < 1:
        raise ValueError("need at least one full batch per epoch")
    return batches


def epoch_order(num_samples: int, *, seed: int, epoch: int) -> list[int]:
    """Deterministic shuffled sample order for one epoch."""
    if num_samples < 1:
        raise ValueError("num_samples must be positive")
    if epoch < 0:
        raise ValueError("epoch must not be negative")
    order = list(range(num_samples))
    random.Random(seed * 1_000_003 + epoch).shuffle(order)
    return order


def update_early_stopping(
    *,
    best_fnmr: float,
    stale_epochs: int,
    metric: float,
    patience: int,
    min_delta: float = 1e-6,
) -> EarlyStopDecision:
    """Update best validation FNMR and stale-epoch counter (lower is better)."""
    if patience < 1:
        raise ValueError("patience must be at least 1")
    if min_delta < 0:
        raise ValueError("min_delta must not be negative")
    if math.isnan(metric):
        raise ValueError("validation metric must not be NaN")
    improved = metric < best_fnmr - min_delta
    if improved:
        return EarlyStopDecision(True, metric, 0, False)
    stale = stale_epochs + 1
    return EarlyStopDecision(False, best_fnmr, stale, stale >= patience)
