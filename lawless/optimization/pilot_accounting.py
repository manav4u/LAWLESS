
from __future__ import annotations

import math
from copy import deepcopy

ACCOUNTING_FIELDS = (
    "candidates_started",
    "episodes_started",
    "episodes_completed",
    "fitnesses_recorded",
    "candidates_committed",
)


class RecoveryAccounting:
    def __init__(self):
        for name in ACCOUNTING_FIELDS:
            setattr(self, name, 0)
        self.active_candidate = None
        self.active_episode = None
        self.receipts = []

    def candidate_start(self, candidate_id, phase="search"):
        if self.active_candidate is not None:
            raise ValueError("Candidate already active")
        if self.active_episode is not None:
            raise ValueError("Episode already active")
        if not isinstance(candidate_id, str) or not candidate_id:
            raise ValueError("Invalid candidate ID")
        if phase not in ("search", "heldout"):
            raise ValueError("Invalid candidate phase")

        self.active_candidate = {
            "id": candidate_id,
            "phase": phase,
            "fitness_recorded": False,
        }
        self.candidates_started += 1

    def episode_start(self, seed):
        if self.active_candidate is None:
            raise ValueError("No active candidate")
        if self.active_candidate["fitness_recorded"]:
            raise ValueError("Cannot start episode after fitness recorded")
        if self.active_episode is not None:
            raise ValueError("Episode already active")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("Invalid episode seed")

        self.active_episode = {"seed": seed}
        self.episodes_started += 1

    def episode_complete(self, result):
        if self.active_episode is None:
            raise ValueError("No active episode")
        if self.active_candidate["fitness_recorded"]:
            raise ValueError("Cannot complete episode after fitness recorded")
        if not isinstance(result, dict):
            raise ValueError("Invalid episode result")

        seed = result.get("seed")
        success = result.get("success")
        steps = result.get("steps")

        if seed != self.active_episode["seed"]:
            raise ValueError("Episode seed mismatch")
        if not isinstance(success, bool):
            raise ValueError("Episode success must be bool")
        if isinstance(steps, bool) or not isinstance(steps, int):
            raise ValueError("Episode steps must be an integer")
        if steps < 0:
            raise ValueError("Episode steps must be nonnegative")

        receipt = {
            "candidate_id": self.active_candidate["id"],
            "phase": self.active_candidate["phase"],
            "seed": self.active_episode["seed"],
            "success": success,
            "steps": steps,
        }
        self.receipts.append(receipt)
        self.episodes_completed += 1
        self.active_episode = None
        return deepcopy(receipt)

    def abandon_interrupted_episode(self):
        if self.active_episode is None:
            return False
        self.active_episode = None
        return True

    def fitness_recorded(self, fitness):
        if self.active_candidate is None:
            raise ValueError("No active candidate")
        if self.active_episode is not None:
            raise ValueError("Episode still active")
        if self.active_candidate["fitness_recorded"]:
            raise ValueError("Fitness already recorded")

        value = float(fitness)
        if not math.isfinite(value):
            raise ValueError("Fitness must be finite")

        self.active_candidate["fitness_recorded"] = True
        self.fitnesses_recorded += 1

    def candidate_committed(self):
        if self.active_candidate is None:
            raise ValueError("No active candidate")
        if self.active_episode is not None:
            raise ValueError("Episode still active")
        if not self.active_candidate["fitness_recorded"]:
            raise ValueError("Fitness not recorded")

        self.candidates_committed += 1
        self.active_candidate = None

    def snapshot(self):
        return {
            "schema_version": 1,
            **{name: getattr(self, name) for name in ACCOUNTING_FIELDS},
            "active_candidate": deepcopy(self.active_candidate),
            "active_episode": deepcopy(self.active_episode),
            "receipts": deepcopy(self.receipts),
        }

    @classmethod
    def restore(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Invalid accounting snapshot")
        if data.get("schema_version") != 1:
            raise ValueError("Unsupported accounting schema")

        obj = cls()
        for name in ACCOUNTING_FIELDS:
            value = data.get(name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(f"Invalid accounting counter: {name}")
            setattr(obj, name, value)

        obj.active_candidate = deepcopy(data.get("active_candidate"))
        obj.active_episode = deepcopy(data.get("active_episode"))
        obj.receipts = deepcopy(data.get("receipts"))
        obj.validate()
        return obj

    def validate(self):
        for name in ACCOUNTING_FIELDS:
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(f"Invalid accounting counter: {name}")

        if not isinstance(self.receipts, list):
            raise ValueError("Invalid receipts")

        if self.episodes_completed != len(self.receipts):
            raise ValueError("Episode receipt count mismatch")

        if self.candidates_committed > self.fitnesses_recorded:
            raise ValueError("Committed candidates exceed fitness records")
        if self.fitnesses_recorded > self.candidates_started:
            raise ValueError("Fitness records exceed candidate starts")
        if self.episodes_completed > self.episodes_started:
            raise ValueError("Completed episodes exceed episode starts")
        # Validate the shapes of the active records before the counter
        # cross-checks below read them, so a malformed snapshot raises
        # ValueError like every other bad field instead of a KeyError or a
        # TypeError escaping the caller's handler.
        if self.active_candidate is not None:
            if not isinstance(self.active_candidate, dict):
                raise ValueError("Invalid active candidate")
            if not isinstance(self.active_candidate.get("id"), str):
                raise ValueError("Invalid active candidate ID")
            if self.active_candidate.get("phase") not in (
                "search", "heldout"
            ):
                raise ValueError("Invalid active candidate phase")
            if not isinstance(
                self.active_candidate.get("fitness_recorded"), bool
            ):
                raise ValueError("Invalid active candidate fitness state")

        if self.active_episode is not None:
            if self.active_candidate is None:
                raise ValueError("Active episode has no candidate")
            if not isinstance(self.active_episode, dict):
                raise ValueError("Invalid active episode")
            seed = self.active_episode.get("seed")
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError("Invalid active episode seed")

        expected_active_candidates = (
            1 if self.active_candidate is not None else 0
        )
        if (
            self.candidates_started
            != self.candidates_committed + expected_active_candidates
        ):
            raise ValueError("Candidate accounting mismatch")

        expected_fitnesses = self.candidates_committed
        if (
            self.active_candidate is not None
            and self.active_candidate["fitness_recorded"]
        ):
            expected_fitnesses += 1
        if self.fitnesses_recorded != expected_fitnesses:
            raise ValueError("Fitness accounting mismatch")

        if self.active_candidate is not None and (
            self.active_candidate["fitness_recorded"]
        ) and self.active_episode is not None:
            raise ValueError("Fitness-recorded candidate has active episode")

        for receipt in self.receipts:
            if not isinstance(receipt, dict):
                raise ValueError("Invalid receipt")
            if not isinstance(receipt.get("candidate_id"), str):
                raise ValueError("Invalid receipt candidate ID")
            if receipt.get("phase") not in ("search", "heldout"):
                raise ValueError("Invalid receipt phase")
            seed = receipt.get("seed")
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError("Invalid receipt seed")
            if not isinstance(receipt.get("success"), bool):
                raise ValueError("Invalid receipt success")
            steps = receipt.get("steps")
            if isinstance(steps, bool) or not isinstance(steps, int):
                raise ValueError("Invalid receipt steps")
            if steps < 0:
                raise ValueError("Invalid receipt steps")

        if self.active_candidate is None:
            if self.active_episode is not None:
                raise ValueError("Active episode without candidate")

        return True

    @property
    def candidates(self):
        return self.candidates_started

    @property
    def episodes(self):
        return self.episodes_completed


PilotAccounting = RecoveryAccounting
