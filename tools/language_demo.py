"""Train and sample the small character-level spiking language model."""

import argparse
from pathlib import Path

from neuromorphic_ai.spiking_language import CharacterVocabulary, SpikingLanguageModel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--length", type=int, default=80)
    parser.add_argument("--hidden", type=int, default=64)
    args = parser.parse_args()

    text = args.corpus.read_text(encoding="utf-8")
    vocabulary = CharacterVocabulary(text)
    model = SpikingLanguageModel(vocabulary, hidden_size=args.hidden)
    model.train_text(text, epochs=args.epochs)
    prompt = args.prompt or text[: min(8, len(text))]
    print(model.generate(prompt, length=args.length))


if __name__ == "__main__":
    main()
