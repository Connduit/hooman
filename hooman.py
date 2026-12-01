"""A minimal spiking coincidence detector with a 1 ms simulation step."""

import argparse
import csv
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sample:
    time_ms: int
    input_spikes: int
    voltage: float
    output_spike: bool


def simulate(
    input_spike_times: Iterable[int],
    duration_ms: int = 41,
    tau_ms: float = 10.0,
    weight: float = 0.6,
) -> Iterator[Sample]:
    """Simulate instantaneous input jumps, exponential leak, and reset to zero."""
    if duration_ms <= 0:
        raise ValueError("duration must be positive")
    if not math.isfinite(tau_ms) or tau_ms <= 0:
        raise ValueError("time constant must be finite and positive")
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("weight must be finite and positive")

    inputs = [0] * duration_ms
    for time_ms in input_spike_times:
        if not 0 <= time_ms < duration_ms:
            raise ValueError("input spike time is outside the simulation")
        inputs[time_ms] += 1

    decay = math.exp(-1.0 / tau_ms)
    voltage = 0.0
    for time_ms, input_spikes in enumerate(inputs):
        voltage = voltage * decay + input_spikes * weight
        output_spike = voltage >= 1.0
        yield Sample(time_ms, input_spikes, voltage, output_spike)
        if output_spike:
            voltage = 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="write both voltage traces to a CSV file")
    args = parser.parse_args()

    traces = {
        "coincident": list(simulate([10, 10])),
        "separated": list(simulate([10, 30])),
    }
    for name, trace in traces.items():
        spike_times = [sample.time_ms for sample in trace if sample.output_spike]
        if spike_times:
            output = ", ".join(f"{time_ms} ms" for time_ms in spike_times)
            print(f"{name}: output spikes at {output}")
        else:
            print(f"{name}: no output spikes")

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["trial", "time_ms", "input_spikes", "voltage", "output_spike"])
            for name, trace in traces.items():
                for sample in trace:
                    writer.writerow([
                        name,
                        sample.time_ms,
                        sample.input_spikes,
                        sample.voltage,
                        int(sample.output_spike),
                    ])


if __name__ == "__main__":
    main()
