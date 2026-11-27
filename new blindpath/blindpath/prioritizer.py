"""Step 4: Decision-making, alert prioritization, and speech formatting."""

from dataclasses import replace
import time

from blindpath.config import BlindPathConfig
from blindpath.models import AlertDecision, DirectedObject, Direction

DIRECTION_ORDER: dict[Direction, int] = {"left": 0, "front": 1, "right": 2}
DIRECTION_PHRASES: dict[Direction, str] = {
    "left": "on your left",
    "front": "in front",
    "right": "on your right",
}


def format_alert_sentence(obj: DirectedObject) -> str:
    """Format a single directed object into a clear spoken phrase."""
    label = obj.detection.label.strip().capitalize()
    phrase = DIRECTION_PHRASES[obj.direction]
    return f"{label} {phrase}."


def format_alert_message(objects: list[DirectedObject]) -> str:
    """Combine prioritized alerts into a concise spoken instruction."""
    return " ".join(format_alert_sentence(obj) for obj in objects)


class AlertPrioritizer:
    """Ranks hazards, suppresses duplicate chatter, and gates speech by cooldown."""

    def __init__(self, config: BlindPathConfig) -> None:
        self._config = config
        self._last_spoken_key: tuple[tuple[str, Direction], ...] = ()
        self._last_spoken_time: float = -float("inf")

    def score_object(self, obj: DirectedObject) -> float:
        """Compute urgency score combining class risk, proximity, and front zone."""
        label = obj.detection.label.lower()
        class_weight = self._config.class_priorities.get(
            label, self._config.default_class_priority
        )
        front_bonus = (
            self._config.front_weight_bonus if obj.direction == "front" else 0.0
        )
        return round(class_weight + (0.60 * obj.proximity) + front_bonus, 4)

    def prioritize(
        self,
        objects: list[DirectedObject],
        now: float | None = None,
        spatial_order: bool = True,
    ) -> AlertDecision:
        """Select top alerts and determine whether the voice assistant should speak."""
        current_time = time.monotonic() if now is None else now
        if not objects:
            return AlertDecision(prioritized_objects=(), message="", should_speak=False)

        scored = [
            replace(obj, priority_score=self.score_object(obj)) for obj in objects
        ]

        # Deduplicate repeated (label, direction) pairs, retaining highest priority.
        best_by_pair: dict[tuple[str, Direction], DirectedObject] = {}
        for obj in scored:
            key = (obj.detection.label.lower(), obj.direction)
            existing = best_by_pair.get(key)
            if existing is None or obj.priority_score > existing.priority_score:
                best_by_pair[key] = obj

        ranked = sorted(
            best_by_pair.values(),
            key=lambda item: (-item.priority_score, DIRECTION_ORDER[item.direction]),
        )
        selected = ranked[: self._config.max_alerts_per_utterance]

        if spatial_order:
            selected = sorted(
                selected, key=lambda item: DIRECTION_ORDER[item.direction]
            )

        alert_key = tuple(
            (obj.detection.label.lower(), obj.direction) for obj in selected
        )
        message = format_alert_message(selected)

        scene_changed = alert_key != self._last_spoken_key
        cooldown_elapsed = (
            current_time - self._last_spoken_time
        ) >= self._config.speak_cooldown_seconds

        should_speak = bool(message) and (scene_changed or cooldown_elapsed)
        if should_speak:
            self._last_spoken_key = alert_key
            self._last_spoken_time = current_time

        return AlertDecision(
            prioritized_objects=tuple(selected),
            message=message,
            should_speak=should_speak,
        )
