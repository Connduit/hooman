"""Run a held-out benchmark for the hierarchical spiking language model.

The vocabulary is built from train.txt only. Validation and test text are never
used for weight updates, and OOV rate is reported explicitly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neuromorphic_ai.concept_language import (
    HierarchicalSpikingLanguageModel,
    HybridSubwordVocabulary,
    WordVocabulary,
)


def read_text(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if len(text.split()) < 2:
        raise ValueError(f"{path} must contain at least two words")
    return text


def print_metrics(name: str, metrics: dict[str, float]) -> None:
    print(
        f"{name}: "
        f"token_accuracy={metrics['token_accuracy']:.4f} "
        f"top3_accuracy={metrics['top_k_accuracy']:.4f} "
        f"perplexity={metrics['perplexity']:.4f} "
        f"oov_rate={metrics['oov_rate']:.4f} "
        f"concept_accuracy={metrics['concept_accuracy']:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument(
        "--concept-map",
        type=Path,
        required=True,
        help='JSON mapping such as {"motor": "equipment", "hot": "state"}.',
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=0.35)
    parser.add_argument("--plasticity-rate", type=float, default=0.0)
    parser.add_argument(
        "--tokenizer",
        choices=("hybrid", "word"),
        default="hybrid",
        help="Use train-derived hybrid subwords or whole-word tokens.",
    )
    args = parser.parse_args()

    train = read_text(args.train)
    validation = read_text(args.validation)
    test = read_text(args.test)
    concept_map = json.loads(args.concept_map.read_text(encoding="utf-8"))
    if not isinstance(concept_map, dict):
        raise ValueError("concept map must be a JSON object")

    vocabulary_type = HybridSubwordVocabulary if args.tokenizer == "hybrid" else WordVocabulary
    vocabulary = vocabulary_type(train)
    concepts = sorted(set(concept_map.values()) | {"other"})
    model = HierarchicalSpikingLanguageModel(
        vocabulary,
        concepts,
        hidden_size=args.hidden,
    )
    model.learn_corpus(
        train,
        concept_for_token=concept_map,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        plasticity_rate=args.plasticity_rate,
    )

    print(f"train_tokens={len(vocabulary.tokenize(train))}")
    print(f"vocabulary_size={len(vocabulary.tokens)}")
    print_metrics(
        "validation",
        model.evaluate_text(validation, concept_for_token=concept_map),
    )
    print_metrics(
        "test",
        model.evaluate_text(test, concept_for_token=concept_map),
    )


if __name__ == "__main__":
    main()
