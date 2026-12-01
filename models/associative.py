"""Event-driven contextual recall using decaying cues and bounded plasticity."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Recall:
    location: str | None
    activity: dict[str, float]


class AssociativeMemory:
    """Store location weights on sparse room–object conjunctions."""

    def __init__(self):
        self.synapses: dict[tuple[str, str], dict[str, float]] = {}
        self.reset_cues()

    def reset_cues(self) -> None:
        """Start an episode with empty working memory and preserve learned weights."""
        self.cues: dict[str, tuple[str, int]] = {}
        self.time_ms = -1

    def _advance(self, time_ms: int) -> None:
        if time_ms < 0 or time_ms < self.time_ms:
            raise ValueError("event times must be nonnegative and nondecreasing")
        self.time_ms = time_ms

    def observe(self, kind: str, value: str, time_ms: int) -> None:
        if kind not in ("room", "object", "distractor"):
            raise ValueError(f"unknown cue kind: {kind}")
        self._advance(time_ms)
        if kind != "distractor":
            self.cues[kind] = value, time_ms

    def _active_cues(self) -> dict[str, tuple[str, float]]:
        active = {}
        for kind, (value, time_ms) in self.cues.items():
            strength = math.exp(-(self.time_ms - time_ms) / 100.0)
            if strength >= 0.2:
                active[kind] = value, strength
        return active

    def learn(self, location: str, time_ms: int) -> bool:
        """Pair an active conjunction with an externally supplied location event."""
        self._advance(time_ms)
        cues = self._active_cues()
        if "room" not in cues or "object" not in cues:
            return False
        room, room_activity = cues["room"]
        item, object_activity = cues["object"]
        step = 0.5 * min(room_activity, object_activity)
        weights = self.synapses.setdefault((room, item), {})
        weights.setdefault(location, 0.0)
        for destination, weight in weights.items():
            target = float(destination == location)
            weights[destination] += step * (target - weight)
        return True

    def recall(self, time_ms: int) -> Recall:
        self._advance(time_ms)
        cues = self._active_cues()
        if not cues:
            return Recall(None, {})
        strength = min(activity for _, activity in cues.values())
        activity: dict[str, float] = {}
        if "room" in cues and "object" in cues:
            key = (cues["room"][0], cues["object"][0])
            candidates = (self.synapses.get(key, {}),)
        else:
            kind, (value, _) = next(iter(cues.items()))
            index = 0 if kind == "room" else 1
            candidates = (
                weights for key, weights in self.synapses.items() if key[index] == value
            )
        for weights in candidates:
            for location, weight in weights.items():
                activity[location] = activity.get(location, 0.0) + strength * weight

        ranked = sorted(activity, key=activity.__getitem__, reverse=True)
        if not ranked:
            return Recall(None, activity)
        winner = ranked[0]
        runner_up = activity[ranked[1]] if len(ranked) > 1 else 0.0
        if activity[winner] < 0.12 or activity[winner] - runner_up < 0.08:
            return Recall(None, activity)
        return Recall(winner, activity)
