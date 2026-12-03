"""Evaluate a saved developmental checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from neuromorphic_ai.developmental import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    args = parser.parse_args()

    model, memory, metadata = load_checkpoint(args.checkpoint)
    metrics = model.evaluate_text(args.test.read_text(encoding="utf-8"))
    print(f"stage={metadata['stage']}")
    print(f"checkpoint_metrics={metadata['metrics']}")
    print(f"stable_facts={len(memory.stable._facts)}")
    print(f"adaptive_facts={len(memory.adaptive._facts)}")
    print(f"episodic_memories={len(memory.episodic)}")
    for key, value in metrics.items():
        print(f"test_{key}={value:.4f}")


if __name__ == "__main__":
    main()
