"""Run the sparse event-driven backend on a native event CSV."""

import argparse
from pathlib import Path

from neuromorphic_ai.event_driven import EventDrivenLIFReservoir, load_event_csv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("events", type=Path)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--learn", action="store_true")
    args = parser.parse_args()

    events, labels = load_event_csv(args.events)
    input_size = max(event.neuron for event in events) + 1
    reservoir = EventDrivenLIFReservoir(input_size, args.hidden)
    output = reservoir.run(events, learn=args.learn)
    possible_dense_updates = len(events) * args.hidden
    sparsity = 1.0 - (len(output) / max(1, possible_dense_updates))
    print(f"input_events={len(events)}")
    print(f"output_spikes={len(output)}")
    print(f"labels={labels}")
    print(f"estimated_update_reduction={sparsity:.4f}")
    print(f"plastic_learning={'on' if args.learn else 'off'}")


if __name__ == "__main__":
    main()
