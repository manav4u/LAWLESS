from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from lawless.optimization.pilot_adapter import PilotAdapter


class PilotTimingAdapter(PilotAdapter):
    """PilotAdapter with runner-supplied candidate context and durable timings.

    This adapter does not alter episode results, accounting, or optimizer state.
    Context must be supplied by the runner before evaluate() and cleared after.
    """

    def __init__(self, *args: Any, timing_path: str | Path, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.timing_path = Path(timing_path)
        self._evaluation_context: dict[str, Any] | None = None

    def set_evaluation_context(
        self,
        *,
        candidate_id: str,
        phase: str,
        method: str,
        generation: int | None,
    ) -> None:
        if phase not in {"search", "heldout"}:
            raise ValueError(f"Invalid evaluation phase: {phase!r}")

        if self._evaluation_context is not None:
            raise RuntimeError("Evaluation context is already active")

        if phase == "heldout" and generation is not None:
            raise ValueError("Heldout evaluations must have generation=None")

        if phase == "search" and generation is None:
            raise ValueError("Search evaluations require a generation")

        self._evaluation_context = {
            "candidate_id": candidate_id,
            "phase": phase,
            "method": method,
            "generation": generation,
        }

    def clear_evaluation_context(self) -> None:
        self._evaluation_context = None

    def run_episode(self, vector, seed):
        context = self._evaluation_context
        if context is None:
            raise RuntimeError(
                "run_episode called without evaluation context"
            )

        context = dict(context)
        started_utc = time.time()
        started_monotonic = time.monotonic()

        result = None
        error = None

        try:
            result = super().run_episode(vector, seed)
            return result
        except BaseException as exc:
            error = {
                "type": type(exc).__name__,
                "message": str(exc),
            }
            raise
        finally:
            elapsed = time.monotonic() - started_monotonic
            ended_utc = time.time()

            record = {
                **context,
                "seed": seed,
                "started_epoch": started_utc,
                "ended_epoch": ended_utc,
                "elapsed_seconds": elapsed,
                "status": "error" if error is not None else "returned",
                "error": error,
            }

            self._append_record(record)

    def _append_record(self, record: dict[str, Any]) -> None:
        self.timing_path.parent.mkdir(parents=True, exist_ok=True)

        encoded = (
            json.dumps(
                record,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")

        fd = os.open(
            self.timing_path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o600,
        )
        try:
            with os.fdopen(fd, "ab", closefd=False) as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
        finally:
            os.close(fd)