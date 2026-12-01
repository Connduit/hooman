"""Train the Hooman temporal detector on a continuous synthetic event stream."""

import random

from event_order import Event
from models.temporal import TemporalDetector


def make_stream(
    seed: int,
    pairs: int,
    source: str,
    destination: str,
    *,
    short_gaps: tuple[int, ...] = (5, 10, 15),
    long_gaps: tuple[int, ...] = (40, 50, 60),
) -> tuple[list[Event], set[int]]:
    random_source = random.Random(seed)
    events = []
    targets = set()
    time_ms = 0
    for _ in range(pairs):
        first, second = random_source.sample(("A", "B", "C"), 2)
        time_ms += random_source.randint(30, 100)
        events.append(Event(time_ms, first))
        gap = random_source.choice(short_gaps + long_gaps)
        time_ms += gap
        events.append(Event(time_ms, second))
        if (first, second) == (source, destination) and gap in short_gaps:
            targets.add(time_ms)
    return events, targets


def main() -> None:
    training = make_stream(1, 600, "A", "B")
    events, targets = make_stream(2, 300, "A", "B")
    detector = TemporalDetector(("A", "B", "C"))
    detector.fit([training])
    spikes = set(detector.predict(events))
    print(f"Detected {len(spikes & targets)}/{len(targets)} targets")
    print(f"False alarms: {len(spikes - targets)}")


if __name__ == "__main__":
    main()
