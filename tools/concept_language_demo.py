"""Train and query the hierarchical word-level spiking language model."""

import argparse
from pathlib import Path

from neuromorphic_ai.concept_language import HierarchicalSpikingLanguageModel, WordVocabulary
from neuromorphic_ai.layered_memory import ExternalMemory, LayeredMemory, StableKnowledge


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--prompt", default="the motor")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--length", type=int, default=12)
    args = parser.parse_args()

    corpus = args.corpus.read_text(encoding="utf-8")
    vocabulary = WordVocabulary(corpus)
    concepts = ["equipment", "state", "action", "other"]
    model = HierarchicalSpikingLanguageModel(vocabulary, concepts)
    model.learn_corpus(
        corpus,
        concept_for_token={
            "motor": "equipment",
            "pump": "equipment",
            "hot": "state",
            "safe": "state",
            "stop": "action",
        },
        epochs=args.epochs,
    )
    memory = LayeredMemory(
        stable=StableKnowledge({"safety": "stop equipment before maintenance"}),
        external=ExternalMemory(),
    )
    response = model.respond(args.prompt, memory, length=args.length)
    print(f"concept={response.concept}")
    print(f"text={response.text}")


if __name__ == "__main__":
    main()
