"""Callback compatibility layer for nanoprofam."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from lightning.pytorch.callbacks import Callback
from lightning.pytorch.utilities.rank_zero import rank_zero_info, rank_zero_warn

from src.utils.callbacks import *  # noqa: F403


class WallClockBudgetCallback(Callback):
    """Stop training once a fixed wall-clock budget is exhausted."""

    def __init__(
        self,
        max_hours: float = 24.0,
        runtime_metadata_filename: str = "training_runtime.json",
    ) -> None:
        super().__init__()
        self.max_hours = max_hours
        self.max_seconds = max_hours * 3600.0
        self.runtime_metadata_filename = runtime_metadata_filename
        self._fit_start_time: float | None = None
        self._stop_triggered = False
        self._stop_reason = "completed_without_budget_stop"

    def _elapsed_seconds(self) -> float:
        if self._fit_start_time is None:
            return 0.0
        return max(0.0, time.time() - self._fit_start_time)

    def on_fit_start(self, trainer, pl_module) -> None:
        self._fit_start_time = time.time()
        rank_zero_info(
            f"WallClockBudgetCallback enabled: max_hours={self.max_hours:.2f}"
        )

    def on_train_batch_end(
        self,
        trainer,
        pl_module,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if self._fit_start_time is None or self._stop_triggered:
            return
        elapsed = self._elapsed_seconds()
        if elapsed >= self.max_seconds:
            self._stop_triggered = True
            self._stop_reason = "budget_exhausted"
            trainer.should_stop = True
            rank_zero_warn(
                "Wall-clock budget reached; stopping training after current batch."
            )

    def on_fit_end(self, trainer, pl_module) -> None:
        elapsed = self._elapsed_seconds()
        payload = {
            "runtime_hours": elapsed / 3600.0,
            "budget_hours": self.max_hours,
            "budget_exhausted": self._stop_triggered,
            "stop_reason": self._stop_reason,
        }
        out_path = Path(trainer.default_root_dir) / self.runtime_metadata_filename
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

