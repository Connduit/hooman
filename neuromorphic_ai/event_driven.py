"""Sparse event-driven spiking primitives.

These components avoid scanning every neuron at every timestep. They provide a
software reference backend that can later be mapped to Lava, SpiNNaker, FPGA,
or another neuromorphic runtime.
"""

from __future__ import annotations

import csv
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class SpikeEvent:
    time: float
    neuron: int
    magnitude: float = 1.0


@dataclass
class Synapse:
    target: int
    weight: float


class SparseSynapses:
    """Outgoing sparse connections indexed by source neuron."""

    def __init__(self) -> None:
        self.connections: dict[int, list[Synapse]] = {}
        self.incoming_connections: dict[int, list[tuple[int, Synapse]]] = {}

    def connect(self, source: int, target: int, weight: float) -> None:
        synapse = Synapse(target, weight)
        self.connections.setdefault(source, []).append(synapse)
        self.incoming_connections.setdefault(target, []).append((source, synapse))

    def propagate(self, source: int, magnitude: float = 1.0) -> list[tuple[int, float]]:
        return [
            (synapse.target, synapse.weight * magnitude)
            for synapse in self.connections.get(source, [])
        ]

    def incoming(self, target: int) -> Iterable[tuple[int, Synapse]]:
        return self.incoming_connections.get(target, [])

    def __len__(self) -> int:
        return sum(len(synapses) for synapses in self.connections.values())


def stdp_delta(
    pre_time: float,
    post_time: float,
    *,
    learning_rate: float = 0.01,
    time_constant: float = 10.0,
) -> float:
    """Return a bounded timing-dependent STDP update."""

    delta = post_time - pre_time
    magnitude = learning_rate * math.exp(-abs(delta) / time_constant)
    return magnitude if delta > 0 else -magnitude


class EventDrivenLIFReservoir:
    """LIF reservoir that updates only neurons reached by spike events."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        leak: float = 0.9,
        threshold: float = 1.0,
        seed: int = 7,
        connection_probability: float = 0.25,
    ) -> None:
        import random

        if not 0.0 < connection_probability <= 1.0:
            raise ValueError("connection_probability must be in (0, 1]")
        rng = random.Random(seed)
        self.hidden_size = hidden_size
        self.leak = leak
        self.threshold = threshold
        self.input_synapses = SparseSynapses()
        self.recurrent_synapses = SparseSynapses()
        self.membrane = [0.0] * hidden_size
        self.last_update = [0.0] * hidden_size
        self.last_pre: dict[int, float] = {}
        self.last_hidden: dict[int, float] = {}
        for source in range(input_size):
            for target in range(hidden_size):
                if rng.random() <= connection_probability:
                    self.input_synapses.connect(
                        source,
                        target,
                        rng.uniform(-0.9, 0.9),
                    )
        for source in range(hidden_size):
            for target in range(hidden_size):
                if rng.random() <= connection_probability:
                    self.recurrent_synapses.connect(
                        source,
                        target,
                        rng.uniform(-0.25, 0.25),
                    )

    def reset_state(self) -> None:
        self.membrane = [0.0] * self.hidden_size
        self.last_update = [0.0] * self.hidden_size
        self.last_pre = {}
        self.last_hidden = {}

    def run(
        self,
        events: Iterable[SpikeEvent],
        *,
        learn: bool = False,
        learning_rate: float = 0.01,
        reset: bool = True,
    ) -> list[SpikeEvent]:
        """Process a stream and optionally apply local STDP updates."""

        if reset:
            self.reset_state()
        last_pre = self.last_pre
        last_hidden = self.last_hidden
        output: list[SpikeEvent] = []

        events = list(events)
        if any(
            previous.time > current.time
            for previous, current in zip(events, events[1:])
        ):
            events.sort(key=lambda event: event.time)
        for input_event in events:
            elapsed = input_event.time
            pending: dict[int, float] = {}
            for target, current in self.input_synapses.propagate(
                input_event.neuron,
                input_event.magnitude,
            ):
                pending[target] = pending.get(target, 0.0) + current
            last_pre[input_event.neuron] = input_event.time

            active = list(pending)
            active_set = set(active)
            index = 0
            while index < len(active):
                neuron = active[index]
                index += 1
                dt = max(0.0, elapsed - self.last_update[neuron])
                self.membrane[neuron] *= self.leak ** dt
                self.membrane[neuron] += pending.pop(neuron, 0.0)
                self.last_update[neuron] = elapsed

                if self.membrane[neuron] < self.threshold:
                    continue
                self.membrane[neuron] -= self.threshold
                spike = SpikeEvent(elapsed, neuron)
                output.append(spike)

                if learn:
                    for source, synapse in self.input_synapses.incoming(neuron):
                        if source in last_pre:
                            synapse.weight = max(
                                -1.0,
                                min(
                                    1.0,
                                    synapse.weight + stdp_delta(
                                        last_pre[source],
                                        elapsed,
                                        learning_rate=learning_rate,
                                    ),
                                ),
                            )
                    for source, synapse in self.recurrent_synapses.incoming(neuron):
                        if source in last_hidden:
                            synapse.weight = max(
                                -1.0,
                                min(
                                    1.0,
                                    synapse.weight + stdp_delta(
                                        last_hidden[source],
                                        elapsed,
                                        learning_rate=learning_rate,
                                    ),
                                ),
                            )

                for target, current in self.recurrent_synapses.propagate(neuron):
                    pending[target] = pending.get(target, 0.0) + current
                    if target not in active_set:
                        active.append(target)
                        active_set.add(target)
                last_hidden[neuron] = elapsed

        self.last_pre = last_pre
        self.last_hidden = last_hidden
        return output


class WorkingMemory:
    """Persistent leaky state for carrying concepts across inputs or turns."""

    def __init__(self, size: int, *, decay: float = 0.95) -> None:
        if size <= 0 or not 0.0 <= decay < 1.0:
            raise ValueError("size must be positive and decay must be in [0, 1)")
        self.state = [0.0] * size
        self.decay = decay

    def update(self, values: Iterable[float]) -> list[float]:
        values = list(values)
        if len(values) != len(self.state):
            raise ValueError("working-memory update has the wrong size")
        self.state = [
            self.decay * old + (1.0 - self.decay) * new
            for old, new in zip(self.state, values)
        ]
        return self.state[:]

    def clear(self) -> None:
        self.state = [0.0] * len(self.state)


class HierarchicalWorkingMemory:
    """Fast, slow, and recent traces to reduce information loss."""

    def __init__(
        self,
        size: int,
        *,
        fast_decay: float = 0.75,
        slow_decay: float = 0.98,
        recent_capacity: int = 16,
    ) -> None:
        if size <= 0 or recent_capacity <= 0:
            raise ValueError("size and recent_capacity must be positive")
        self.fast_decay = fast_decay
        self.slow_decay = slow_decay
        self.fast = [0.0] * size
        self.slow = [0.0] * size
        self.recent: deque[list[float]] = deque(maxlen=recent_capacity)

    @property
    def state(self) -> list[float]:
        return self.fast + self.slow

    def update(self, values: Iterable[float]) -> list[float]:
        values = list(values)
        if len(values) != len(self.fast):
            raise ValueError("working-memory update has the wrong size")
        self.fast = [
            self.fast_decay * old + (1.0 - self.fast_decay) * new
            for old, new in zip(self.fast, values)
        ]
        self.slow = [
            self.slow_decay * old + (1.0 - self.slow_decay) * new
            for old, new in zip(self.slow, values)
        ]
        self.recent.append(values)
        return self.state

    def recall_recent(self) -> list[list[float]]:
        return [trace[:] for trace in self.recent]

    def consolidate_recent(self) -> None:
        if not self.recent:
            return
        for index in range(len(self.slow)):
            average = sum(trace[index] for trace in self.recent) / len(self.recent)
            self.slow[index] = max(self.slow[index], average)

    def clear(self) -> None:
        self.fast = [0.0] * len(self.fast)
        self.slow = [0.0] * len(self.slow)
        self.recent.clear()


def load_event_csv(path: str | Path) -> tuple[list[SpikeEvent], dict[str, int]]:
    """Load native events from ``timestamp,channel,magnitude,label`` CSV."""

    with Path(path).open(newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"timestamp", "channel", "magnitude"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(
                "event CSV requires timestamp, channel, and magnitude columns"
            )
        channels: dict[str, int] = {}
        events = []
        labels: dict[str, int] = {}
        for row in reader:
            channel = row["channel"]
            channels.setdefault(channel, len(channels))
            events.append(
                SpikeEvent(
                    float(row["timestamp"]),
                    channels[channel],
                    float(row["magnitude"]),
                )
            )
            if row.get("label"):
                labels.setdefault(row["label"], len(labels))
        return events, labels
