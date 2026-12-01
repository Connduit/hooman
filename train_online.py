"""Compare online adaptation with frozen weights under a timing shift."""

import argparse
from copy import deepcopy
from pathlib import Path

from models.temporal import TemporalDetector
from train_temporal import make_stream


def report(label: str, spikes: set[int], targets: set[int]) -> None:
    print(
        f"{label}: {len(spikes & targets)}/{len(targets)} detected, "
        f"{len(spikes - targets)} false alarms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="save the adapted weights as JSON")
    args = parser.parse_args()

    frozen = TemporalDetector(("A", "B", "C"))
    frozen.fit([make_stream(1, 600, "A", "B")])
    online = deepcopy(frozen)

    events, targets = make_stream(
        3, 1800, "A", "B", short_gaps=(25, 28, 30), long_gaps=(60, 70, 80)
    )
    frozen_spikes = set(frozen.predict(events))
    online_spikes = {
        event.time_ms
        for event, fired in online.adapt(events, lambda event: event.time_ms in targets)
        if fired
    }
    for label, window in (("Early shift", events[:600]), ("Late shift", events[-600:])):
        timestamps = {event.time_ms for event in window}
        report(f"{label}, frozen", frozen_spikes & timestamps, targets & timestamps)
        report(f"{label}, online", online_spikes & timestamps, targets & timestamps)

    retention_events, retention_targets = make_stream(2, 300, "A", "B")
    report("Original timing, frozen", set(frozen.predict(retention_events)), retention_targets)
    report("Original timing, adapted", set(online.predict(retention_events)), retention_targets)

    if args.checkpoint is not None:
        online.save(args.checkpoint)
        print(f"Saved adapted weights to {args.checkpoint}")


if __name__ == "__main__":
    main()
