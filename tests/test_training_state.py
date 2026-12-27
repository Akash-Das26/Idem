"""Tests for framework-independent training resume and early-stopping logic."""

from __future__ import annotations

import pytest

from idem.training.state import (
    CHECKPOINT_VERSION,
    batches_per_epoch,
    epoch_order,
    plan_resume,
    update_early_stopping,
)


def test_fresh_run_plan() -> None:
    plan = plan_resume(None, epochs=5)
    assert plan.start_epoch == 0
    assert plan.skip_batches == 0
    assert plan.global_step == 0
    assert plan.best_fnmr == float("inf")
    assert plan.stale_epochs == 0
    assert not plan.legacy_checkpoint


def test_mid_epoch_checkpoint_resumes_same_epoch_at_batch_position() -> None:
    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "epoch": 2,
        "epoch_completed": False,
        "batch_in_epoch": 7,
        "global_step": 61,
        "best_fnmr": 0.12,
        "stale_epochs": 1,
        "epoch_loss_sum": 4.5,
        "epoch_loss_count": 7,
    }
    plan = plan_resume(checkpoint, epochs=5)
    assert plan.start_epoch == 2
    assert plan.skip_batches == 7
    assert plan.global_step == 61
    assert plan.best_fnmr == 0.12
    assert plan.stale_epochs == 1
    assert plan.epoch_loss_sum == 4.5
    assert plan.epoch_loss_count == 7


def test_epoch_end_checkpoint_starts_next_epoch() -> None:
    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "epoch": 2,
        "epoch_completed": True,
        "batch_in_epoch": 40,
        "global_step": 120,
        "best_fnmr": 0.1,
        "stale_epochs": 2,
    }
    plan = plan_resume(checkpoint, epochs=5)
    assert plan.start_epoch == 3
    assert plan.skip_batches == 0
    assert plan.stale_epochs == 2


def test_completed_last_epoch_finishes_training() -> None:
    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "epoch": 4,
        "epoch_completed": True,
        "batch_in_epoch": 10,
        "global_step": 50,
        "best_fnmr": 0.1,
    }
    plan = plan_resume(checkpoint, epochs=5)
    assert plan.start_epoch == 5


def test_legacy_checkpoint_starts_next_epoch() -> None:
    checkpoint = {"epoch": 1, "step": 12, "best_fnmr": 0.2}
    plan = plan_resume(checkpoint, epochs=5)
    assert plan.start_epoch == 2
    assert plan.skip_batches == 0
    assert plan.legacy_checkpoint


@pytest.mark.parametrize(
    "checkpoint",
    [
        {"checkpoint_version": 99, "epoch": 0, "epoch_completed": True},
        {"checkpoint_version": CHECKPOINT_VERSION, "epoch": 0, "epoch_completed": "yes"},
        {"checkpoint_version": CHECKPOINT_VERSION, "epoch": -1, "epoch_completed": False},
        {
            "checkpoint_version": CHECKPOINT_VERSION,
            "epoch": 0,
            "epoch_completed": False,
            "batch_in_epoch": -1,
        },
        {
            "checkpoint_version": CHECKPOINT_VERSION,
            "epoch": 0,
            "epoch_completed": True,
            "step": -3,
        },
        {
            "checkpoint_version": CHECKPOINT_VERSION,
            "epoch": 0,
            "epoch_completed": True,
            "stale_epochs": -1,
        },
    ],
)
def test_invalid_checkpoints_fail_closed(checkpoint: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        plan_resume(checkpoint, epochs=3)


def test_batches_per_epoch_drops_partial_batch() -> None:
    assert batches_per_epoch(11, 4) == 2
    with pytest.raises(ValueError):
        batches_per_epoch(3, 4)
    with pytest.raises(ValueError):
        batches_per_epoch(8, 1)


def test_epoch_order_is_deterministic_permutation() -> None:
    first = epoch_order(20, seed=3, epoch=1)
    again = epoch_order(20, seed=3, epoch=1)
    assert first == again
    assert sorted(first) == list(range(20))
    assert first != epoch_order(20, seed=3, epoch=2)
    assert first != epoch_order(20, seed=4, epoch=1)
    with pytest.raises(ValueError):
        epoch_order(20, seed=3, epoch=-1)


def test_early_stopping_tracks_best_and_patience() -> None:
    result = update_early_stopping(best_fnmr=float("inf"), stale_epochs=0, metric=0.2, patience=2)
    assert result.improved and result.best_fnmr == 0.2 and result.stale_epochs == 0
    result = update_early_stopping(best_fnmr=0.2, stale_epochs=0, metric=0.25, patience=2)
    assert not result.improved and result.best_fnmr == 0.2 and result.stale_epochs == 1
    assert not result.should_stop
    result = update_early_stopping(best_fnmr=0.2, stale_epochs=1, metric=0.2, patience=2)
    assert not result.improved and result.stale_epochs == 2 and result.should_stop
    result = update_early_stopping(best_fnmr=0.2, stale_epochs=1, metric=0.15, patience=2)
    assert result.improved and result.stale_epochs == 0 and not result.should_stop
