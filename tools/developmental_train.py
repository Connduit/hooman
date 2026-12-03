"""Train and save baby, adolescent, or adult developmental checkpoints."""

from __future__ import annotations

import argparse
from pathlib import Path

from neuromorphic_ai.developmental import (
    STAGES,
    load_checkpoint,
    make_new_model,
    save_checkpoint,
)
from neuromorphic_ai.layered_memory import LayeredMemory


def read(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if len(text.split()) < 2:
        raise ValueError(f"{path} must contain at least two words")
    return text


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--epochs", type=int)
    args = parser.parse_args()

    config = STAGES[args.stage]
    train = read(args.train)
    validation = read(args.validation)
    if args.resume:
        model, memory, metadata = load_checkpoint(args.resume)
        if len(model.reservoir.membrane) != args.hidden:
            raise ValueError(
                "resumed checkpoint hidden size differs; use the original --hidden"
            )
        print(f"resuming_stage={metadata['stage']}")
    else:
        model = make_new_model(train, hidden_size=args.hidden, config=config)
        memory = LayeredMemory()

    epochs = args.epochs or config.epochs
    for epoch in range(epochs):
        model.learn_corpus(
            train,
            concept_for_token={},
            epochs=1,
            plasticity_rate=config.plasticity_rate,
        )
        metrics = model.evaluate_text(validation)
        print(
            f"stage={args.stage} epoch={epoch + 1}/{epochs} "
            f"validation_perplexity={metrics['perplexity']:.4f}"
        )

    final_metrics = model.evaluate_text(validation)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        args.output,
        model,
        memory,
        stage=args.stage,
        metrics=final_metrics,
    )
    print(f"checkpoint_saved={args.output}")


if __name__ == "__main__":
    main()
