"""Interactive demo for the persistent event-driven language state."""

import argparse
from pathlib import Path

from neuromorphic_ai.concept_language import (
    StreamingHierarchicalSpikingLanguageModel,
    WordVocabulary,
)
from neuromorphic_ai.layered_memory import LayeredMemory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    args = parser.parse_args()

    corpus = args.corpus.read_text(encoding="utf-8")
    vocabulary = WordVocabulary(corpus)
    model = StreamingHierarchicalSpikingLanguageModel(
        vocabulary,
        ["equipment", "state", "action", "other"],
    )
    model.learn_corpus(
        corpus,
        concept_for_token={
            "motor": "equipment",
            "pump": "equipment",
            "hot": "state",
            "safe": "state",
            "stop": "action",
        },
        epochs=2,
    )
    memory = LayeredMemory()
    print("Streaming mode. Type 'quit' to exit.")
    while True:
        prompt = input("> ").strip()
        if prompt.lower() == "quit":
            break
        memory.remember(prompt, importance=0.5)
        response = model.respond(prompt, memory, length=8)
        print(f"[{response.concept}] {response.text}")


if __name__ == "__main__":
    main()
