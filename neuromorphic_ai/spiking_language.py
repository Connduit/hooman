"""A small character-level spiking language model.

This is intentionally a research-scale language layer. It predicts the next
character using a spiking reservoir and a trainable readout, so it can run on
the standard library without pretending to be a modern foundation model.
"""

from __future__ import annotations

import random
from typing import Sequence

from .core import SpikingReservoir, Vector, dot, softmax


class CharacterVocabulary:
    def __init__(self, text: str) -> None:
        self.tokens = sorted(set(text))
        if not self.tokens:
            raise ValueError("language corpus must contain at least one character")
        self.to_id = {token: index for index, token in enumerate(self.tokens)}

    def encode(self, text: str) -> list[int]:
        unknown = sorted(set(text) - set(self.to_id))
        if unknown:
            raise ValueError(f"text contains characters outside vocabulary: {unknown}")
        return [self.to_id[token] for token in text]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self.tokens[index] for index in ids)


class SpikingLanguageModel:
    """Next-character predictor with a stable spiking core and plastic readout."""

    def __init__(self, vocabulary: CharacterVocabulary, hidden_size: int = 64, *, seed: int = 7):
        self.vocabulary = vocabulary
        self.reservoir = SpikingReservoir(len(vocabulary.tokens), hidden_size, seed=seed)
        rng = random.Random(seed + 1)
        self.weights = [
            [rng.uniform(-0.05, 0.05) for _ in range(hidden_size)]
            for _ in vocabulary.tokens
        ]
        self.bias = [0.0] * len(vocabulary.tokens)

    def _one_hot(self, token_id: int) -> Vector:
        frame = [0.0] * len(self.vocabulary.tokens)
        frame[token_id] = 1.0
        return frame

    def predict_next(self, context: str) -> str:
        token_ids = self.vocabulary.encode(context)
        sequence = [self._one_hot(token_id) for token_id in token_ids]
        features = self.reservoir.encode(sequence or [self._one_hot(0)])
        scores = [
            dot(weights, features) + bias
            for weights, bias in zip(self.weights, self.bias)
        ]
        return self.vocabulary.tokens[max(range(len(scores)), key=scores.__getitem__)]

    def train_text(self, text: str, *, epochs: int = 5, learning_rate: float = 0.5) -> None:
        token_ids = self.vocabulary.encode(text)
        if len(token_ids) < 2:
            raise ValueError("language text must contain at least two characters")
        for _ in range(epochs):
            for position in range(1, len(token_ids)):
                context = [self._one_hot(token_id) for token_id in token_ids[:position]]
                features = self.reservoir.encode(context)
                scores = [
                    dot(weights, features) + bias
                    for weights, bias in zip(self.weights, self.bias)
                ]
                probabilities = softmax(scores)
                target = token_ids[position]
                for output, probability in enumerate(probabilities):
                    error = (1.0 if output == target else 0.0) - probability
                    for feature, value in enumerate(features):
                        self.weights[output][feature] += learning_rate * error * value
                    self.bias[output] += learning_rate * error

    def generate(self, prompt: str, *, length: int = 80) -> str:
        generated = prompt
        for _ in range(length):
            generated += self.predict_next(generated)
        return generated
