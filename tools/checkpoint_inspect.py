"""Inspect a developmental checkpoint without loading it for inference."""

import argparse
from pathlib import Path

from neuromorphic_ai.developmental import CheckpointManager


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()

    manager = CheckpointManager(args.checkpoint.parent)
    details = manager.inspect(args.checkpoint.name)
    for key, value in details.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
