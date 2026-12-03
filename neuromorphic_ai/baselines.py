"""Small, reproducible language-model baselines."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict

from .concept_language import HybridSubwordVocabulary
from .core import Vector, dot, softmax


def _metrics(
    correct: int,
    top_correct: int,
    loss: float,
    count: int,
) -> dict[str, float]:
    return {
        "token_accuracy": correct / count,
        "top_k_accuracy": top_correct / count,
        "cross_entropy": loss / count,
        "perplexity": math.exp(loss / count),
    }


class UnigramBaseline:
    """Predict tokens from training-set frequency with add-one smoothing."""

    def __init__(self, vocabulary: HybridSubwordVocabulary) -> None:
        self.vocabulary = vocabulary
        self.counts = Counter()
        self.total = 0

    def train(self, text: str) -> None:
        self.counts.update(self.vocabulary.encode(text))
        self.total = sum(self.counts.values())

    def evaluate(self, text: str, top_k: int = 3) -> dict[str, float]:
        targets = self.vocabulary.encode(text)[1:]
        vocabulary_size = len(self.vocabulary.tokens)
        denominator = self.total + vocabulary_size
        probabilities = [
            (self.counts.get(index, 0) + 1) / denominator
            for index in range(vocabulary_size)
        ]
        ranked = sorted(
            range(vocabulary_size),
            key=probabilities.__getitem__,
            reverse=True,
        )
        correct = sum(ranked[0] == target for target in targets)
        top_correct = sum(target in ranked[:top_k] for target in targets)
        loss = -sum(math.log(probabilities[target]) for target in targets)
        return _metrics(correct, top_correct, loss, len(targets))


class NGramBaseline:
    """Interpolated-free add-one n-gram baseline for order 1, 2, or 3."""

    def __init__(self, vocabulary: HybridSubwordVocabulary, order: int = 2) -> None:
        if order < 1:
            raise ValueError("n-gram order must be positive")
        self.vocabulary = vocabulary
        self.order = order
        self.counts: dict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
        self.totals: Counter[tuple[int, ...]] = Counter()

    def train(self, text: str) -> None:
        tokens = self.vocabulary.encode(text)
        for position in range(1, len(tokens)):
            context = tuple(tokens[max(0, position - self.order):position])
            self.counts[context][tokens[position]] += 1
            self.totals[context] += 1

    def evaluate(self, text: str, top_k: int = 3) -> dict[str, float]:
        tokens = self.vocabulary.encode(text)
        vocabulary_size = len(self.vocabulary.tokens)
        correct = 0
        top_correct = 0
        loss = 0.0
        for position in range(1, len(tokens)):
            context = tuple(tokens[max(0, position - self.order):position])
            denominator = self.totals[context] + vocabulary_size
            probabilities = [
                (self.counts[context].get(index, 0) + 1) / denominator
                for index in range(vocabulary_size)
            ]
            target = tokens[position]
            ranked = sorted(
                range(vocabulary_size),
                key=probabilities.__getitem__,
                reverse=True,
            )
            correct += int(ranked[0] == target)
            top_correct += int(target in ranked[:top_k])
            loss -= math.log(probabilities[target])
        return _metrics(correct, top_correct, loss, len(tokens) - 1)


class DenseOnlineLanguageModel:
    """Dense softmax baseline using a fixed-width token context."""

    def __init__(
        self,
        vocabulary: HybridSubwordVocabulary,
        *,
        context_size: int = 8,
        seed: int = 7,
    ) -> None:
        self.vocabulary = vocabulary
        self.context_size = context_size
        feature_count = len(vocabulary.tokens) * context_size
        rng = random.Random(seed)
        self.weights = [
            [rng.uniform(-0.01, 0.01) for _ in range(feature_count)]
            for _ in vocabulary.tokens
        ]
        self.bias = [0.0] * len(vocabulary.tokens)

    def _features(self, context: list[int]) -> Vector:
        context = context[-self.context_size:]
        context = [0] * (self.context_size - len(context)) + context
        features = [0.0] * (len(self.vocabulary.tokens) * self.context_size)
        for position, token in enumerate(context):
            features[position * len(self.vocabulary.tokens) + token] = 1.0
        return features

    def _scores(self, features: Vector) -> Vector:
        return [
            dot(weights, features) + bias
            for weights, bias in zip(self.weights, self.bias)
        ]

    def train(self, text: str, *, epochs: int = 5, learning_rate: float = 0.2) -> None:
        tokens = self.vocabulary.encode(text)
        for _ in range(epochs):
            for position in range(1, len(tokens)):
                features = self._features(tokens[:position])
                probabilities = softmax(self._scores(features))
                target = tokens[position]
                for output, probability in enumerate(probabilities):
                    error = (1.0 if output == target else 0.0) - probability
                    for feature, value in enumerate(features):
                        self.weights[output][feature] += learning_rate * error * value
                    self.bias[output] += learning_rate * error

    def evaluate(self, text: str, top_k: int = 3) -> dict[str, float]:
        tokens = self.vocabulary.encode(text)
        correct = 0
        top_correct = 0
        loss = 0.0
        for position in range(1, len(tokens)):
            probabilities = softmax(self._scores(self._features(tokens[:position])))
            target = tokens[position]
            ranked = sorted(
                range(len(probabilities)),
                key=probabilities.__getitem__,
                reverse=True,
            )
            correct += int(ranked[0] == target)
            top_correct += int(target in ranked[:top_k])
            loss -= math.log(max(probabilities[target], 1e-12))
        return _metrics(correct, top_correct, loss, len(tokens) - 1)
