"""Hierarchical word-level spiking language model.

Unlike the character demo, this model has two explicit prediction heads:

* a concept head that predicts the semantic category of the next word;
* a token head that predicts the next word or punctuation token.

Both heads read the same event-driven recurrent state. The model is deliberately
small, but its training objective is closer to a hierarchical language system
than a character classifier.
"""

from __future__ import annotations

import math
import re
import random
import copy
from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterable

from .layered_memory import LayeredMemory, MemoryResult
from .core import SpikingReservoir, Vector, dot, softmax
from .event_driven import (
    EventDrivenLIFReservoir,
    HierarchicalWorkingMemory,
    SpikeEvent,
)


TOKEN_PATTERN = re.compile(r"[A-Za-z0-9']+|[.!?,;:]")


class WordVocabulary:
    """A compact word/subword-like vocabulary with an unknown token."""

    unknown = "<unk>"

    def __init__(self, corpus: str) -> None:
        tokens = sorted(set(TOKEN_PATTERN.findall(corpus.lower())))
        self.tokens = [self.unknown] + tokens
        self.to_id = {token: index for index, token in enumerate(self.tokens)}
        self._token_cache: dict[str, list[str]] = {}
        self._encode_cache: dict[str, list[int]] = {}

    def tokenize(self, text: str) -> list[str]:
        if text not in self._token_cache:
            self._token_cache[text] = TOKEN_PATTERN.findall(text.lower())
        return self._token_cache[text][:]

    def encode(self, text: str) -> list[int]:
        cache = getattr(self, "_encode_cache", {})
        self._encode_cache = cache
        if text not in self._encode_cache:
            self._encode_cache[text] = [
                self.to_id.get(token, 0) for token in self.tokenize(text)
            ]
        return self._encode_cache[text][:]

    def decode(self, ids: Iterable[int]) -> str:
        output = ""
        punctuation = {".", "!", "?", ",", ";", ":"}
        for token_id in ids:
            token = self.tokens[token_id]
            if token in punctuation:
                output = output.rstrip() + token
            else:
                output += ("" if not output else " ") + token
        return output


class HybridSubwordVocabulary(WordVocabulary):
    """Keep frequent words whole and decompose rare words into characters.

    This avoids turning every unseen word into one `<unk>` token while keeping
    the implementation small and deterministic. It is a practical first step
    toward BPE or unigram subword tokenization.
    """

    def __init__(self, corpus: str, *, min_word_frequency: int = 2) -> None:
        words = TOKEN_PATTERN.findall(corpus.lower())
        frequencies: dict[str, int] = {}
        for token in words:
            if token.isalnum() or "'" in token:
                frequencies[token] = frequencies.get(token, 0) + 1
        self.base_words = {
            token for token, count in frequencies.items()
            if count >= min_word_frequency
        }
        characters = {
            character
            for word in frequencies
            for character in word
        }
        punctuation = {token for token in words if not token.isalnum() and "'" not in token}
        self.tokens = [self.unknown] + sorted(
            self.base_words | characters | punctuation
        )
        self.to_id = {token: index for index, token in enumerate(self.tokens)}
        self._token_cache = {}
        self._encode_cache = {}

    def tokenize(self, text: str) -> list[str]:
        if not hasattr(self, "_token_cache"):
            self._token_cache = {}
        if text in self._token_cache:
            return self._token_cache[text][:]
        output: list[str] = []
        for token in TOKEN_PATTERN.findall(text.lower()):
            if token in self.base_words or token in self.to_id and len(token) == 1:
                output.append(token)
            elif token in self.to_id:
                output.append(token)
            else:
                output.extend(token)
        self._token_cache[text] = output
        return output[:]


@dataclass(frozen=True)
class LanguageExample:
    context: str
    next_token: str
    concept: str


@dataclass(frozen=True)
class ModelResponse:
    text: str
    concept: str
    memories: list[MemoryResult]


class HierarchicalSpikingLanguageModel:
    """A two-head word-level language model with a concept-level state."""

    def __init__(
        self,
        vocabulary: WordVocabulary,
        concepts: Iterable[str],
        *,
        hidden_size: int = 96,
        seed: int = 7,
        replay_capacity: int = 0,
        replay_per_update: int = 0,
    ) -> None:
        self.vocabulary = vocabulary
        self.concepts = list(dict.fromkeys(concepts))
        if not self.concepts:
            raise ValueError("at least one concept is required")
        self.concept_to_id = {
            concept: index for index, concept in enumerate(self.concepts)
        }
        self.reservoir = SpikingReservoir(
            len(vocabulary.tokens),
            hidden_size,
            seed=seed,
        )
        rng = random.Random(seed + 1)
        self.token_weights = self._random_head(rng, len(vocabulary.tokens), hidden_size)
        self.token_bias = [0.0] * len(vocabulary.tokens)
        self.concept_weights = self._random_head(rng, len(self.concepts), hidden_size)
        self.concept_bias = [0.0] * len(self.concepts)
        self.language_replay: deque[LanguageExample] = deque(maxlen=replay_capacity)
        self.replay_per_update = replay_per_update
        self.replay_rng = random.Random(seed + 2)

    @staticmethod
    def _random_head(rng: random.Random, outputs: int, features: int) -> list[Vector]:
        return [
            [rng.uniform(-0.05, 0.05) for _ in range(features)]
            for _ in range(outputs)
        ]

    def concept_state(self, context: str) -> Vector:
        token_ids = self.vocabulary.encode(context)
        frames = []
        for token_id in token_ids:
            frame = [0.0] * len(self.vocabulary.tokens)
            frame[token_id] = 1.0
            frames.append(frame)
        if not frames:
            frames = [[1.0] + [0.0] * (len(self.vocabulary.tokens) - 1)]
        return self.reservoir.encode(frames)

    def _scores(self, head: list[Vector], bias: Vector, state: Vector) -> Vector:
        return [dot(weights, state) + value for weights, value in zip(head, bias)]

    def token_scores(self, context: str) -> Vector:
        return self._scores(
            self.token_weights,
            self.token_bias,
            self.concept_state(context),
        )

    def predict_concept(self, context: str) -> str:
        state = self.concept_state(context)
        scores = self._scores(self.concept_weights, self.concept_bias, state)
        index = max(range(len(scores)), key=scores.__getitem__)
        return self.concepts[index]

    def predict_next_token(self, context: str) -> str:
        scores = self.token_scores(context)
        index = max(range(len(scores)), key=scores.__getitem__)
        return self.vocabulary.tokens[index]

    def _update_head(
        self,
        head: list[Vector],
        bias: Vector,
        state: Vector,
        target: int,
        *,
        learning_rate: float,
    ) -> None:
        probabilities = softmax(self._scores(head, bias, state))
        for output, probability in enumerate(probabilities):
            error = (1.0 if output == target else 0.0) - probability
            for feature, value in enumerate(state):
                head[output][feature] += learning_rate * error * value
            bias[output] += learning_rate * error

    def learn(
        self,
        examples: Iterable[LanguageExample],
        *,
        epochs: int = 5,
        learning_rate: float = 0.35,
        plasticity_rate: float = 0.0,
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        examples = list(examples)
        total_steps = max(1, len(examples) * epochs)
        completed_steps = 0
        for _ in range(epochs):
            for example in examples:
                self._learn_one(
                    example,
                    learning_rate=learning_rate,
                    plasticity_rate=plasticity_rate,
                )
                if self.language_replay.maxlen:
                    replay = self.replay_rng.sample(
                        list(self.language_replay),
                        min(self.replay_per_update, len(self.language_replay)),
                    )
                    for replay_example in replay:
                        self._learn_one(
                            replay_example,
                            learning_rate=learning_rate * 0.5,
                            plasticity_rate=0.0,
                        )
                    self.language_replay.append(example)
                completed_steps += 1
                if progress:
                    progress(completed_steps, total_steps)

    def _learn_one(
        self,
        example: LanguageExample,
        *,
        learning_rate: float,
        plasticity_rate: float,
    ) -> None:
        target_token = self.vocabulary.to_id.get(example.next_token.lower())
        target_concept = self.concept_to_id.get(example.concept)
        if target_token is None or target_concept is None:
            raise ValueError("training example contains an unknown target")
        state = self.concept_state(example.context)
        self._update_head(
            self.token_weights,
            self.token_bias,
            state,
            target_token,
            learning_rate=learning_rate,
        )
        self._update_head(
            self.concept_weights,
            self.concept_bias,
            state,
            target_concept,
            learning_rate=learning_rate,
        )
        if plasticity_rate:
            self.reservoir.adapt(
                [
                    self._one_hot(token_id)
                    for token_id in self.vocabulary.encode(example.context)
                ]
                or [[1.0] + [0.0] * (len(self.vocabulary.tokens) - 1)],
                learning_rate=plasticity_rate,
            )

    def learn_corpus(
        self,
        corpus: str,
        *,
        concept_for_token: dict[str, str],
        epochs: int = 5,
        learning_rate: float = 0.35,
        plasticity_rate: float = 0.0,
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        tokens = self.vocabulary.tokenize(corpus)
        examples = [
            LanguageExample(
                context=" ".join(tokens[:position]),
                next_token=tokens[position],
                concept=concept_for_token.get(tokens[position], "other"),
            )
            for position in range(1, len(tokens))
        ]
        self.learn(
            examples,
            epochs=epochs,
            learning_rate=learning_rate,
            plasticity_rate=plasticity_rate,
            progress=progress,
        )

    def evaluate_text(
        self,
        text: str,
        *,
        concept_for_token: dict[str, str] | None = None,
        top_k: int = 3,
    ) -> dict[str, float]:
        """Evaluate next-token and optional concept predictions on held-out text."""

        tokens = self.vocabulary.tokenize(text)
        if len(tokens) < 2:
            raise ValueError("evaluation text must contain at least two tokens")
        total_loss = 0.0
        correct = 0
        top_k_correct = 0
        concept_correct = 0
        concept_total = 0
        unknown_targets = 0

        for position in range(1, len(tokens)):
            context = " ".join(tokens[:position])
            target_id = self.vocabulary.to_id.get(tokens[position], 0)
            if target_id == 0:
                unknown_targets += 1
            probabilities = softmax(self.token_scores(context))
            total_loss -= math.log(max(probabilities[target_id], 1e-12))
            ranked = sorted(
                range(len(probabilities)),
                key=probabilities.__getitem__,
                reverse=True,
            )
            correct += int(ranked[0] == target_id)
            top_k_correct += int(target_id in ranked[:top_k])

            if concept_for_token is not None:
                expected = concept_for_token.get(tokens[position], "other")
                if expected in self.concept_to_id:
                    concept_total += 1
                    concept_correct += int(self.predict_concept(context) == expected)

        count = len(tokens) - 1
        return {
            "token_accuracy": correct / count,
            "top_k_accuracy": top_k_correct / count,
            "cross_entropy": total_loss / count,
            "perplexity": math.exp(total_loss / count),
            "oov_rate": unknown_targets / count,
            "concept_accuracy": (
                concept_correct / concept_total if concept_total else 0.0
            ),
            "concept_examples": float(concept_total),
        }

    def _one_hot(self, token_id: int) -> Vector:
        frame = [0.0] * len(self.vocabulary.tokens)
        frame[token_id] = 1.0
        return frame

    def generate(self, prompt: str, *, length: int = 20) -> str:
        generated = prompt.strip()
        for _ in range(length):
            next_token = self.predict_next_token(generated)
            generated = f"{generated} {next_token}".strip()
        return generated

    def respond(
        self,
        prompt: str,
        memory: LayeredMemory,
        *,
        length: int = 20,
    ) -> ModelResponse:
        memories = memory.retrieve(prompt)
        retrieved_text = " ".join(result.text for result in memories[:2])
        context = f"{prompt} {retrieved_text}".strip()
        return ModelResponse(
            text=self.generate(context, length=length),
            concept=self.predict_concept(context),
            memories=memories,
        )

    def snapshot(self) -> dict:
        """Capture trainable state for validation-based checkpoint selection."""

        return copy.deepcopy(
            {
                "token_weights": self.token_weights,
                "token_bias": self.token_bias,
                "concept_weights": self.concept_weights,
                "concept_bias": self.concept_bias,
                "input_weights": self.reservoir.input_weights,
                "recurrent_weights": self.reservoir.recurrent_weights,
            }
        )

    def restore(self, state: dict) -> None:
        self.token_weights = copy.deepcopy(state["token_weights"])
        self.token_bias = copy.deepcopy(state["token_bias"])
        self.concept_weights = copy.deepcopy(state["concept_weights"])
        self.concept_bias = copy.deepcopy(state["concept_bias"])
        self.reservoir.input_weights = copy.deepcopy(state["input_weights"])
        self.reservoir.recurrent_weights = copy.deepcopy(state["recurrent_weights"])


class StreamingHierarchicalSpikingLanguageModel:
    """Persistent event-driven language state for multi-turn interaction."""

    def __init__(
        self,
        vocabulary: WordVocabulary,
        concepts: Iterable[str],
        *,
        hidden_size: int = 96,
        seed: int = 7,
        replay_capacity: int = 128,
        replay_per_update: int = 1,
    ) -> None:
        self.vocabulary = vocabulary
        self.concepts = list(dict.fromkeys(concepts))
        self.concept_to_id = {
            concept: index for index, concept in enumerate(self.concepts)
        }
        self.reservoir = EventDrivenLIFReservoir(
            len(vocabulary.tokens),
            hidden_size,
            threshold=0.5,
            seed=seed,
            connection_probability=0.35,
        )
        self.working_memory = HierarchicalWorkingMemory(
            hidden_size,
            recent_capacity=16,
        )
        rng = random.Random(seed + 1)
        self.token_weights = HierarchicalSpikingLanguageModel._random_head(
            rng,
            len(vocabulary.tokens),
            hidden_size * 2,
        )
        self.token_bias = [0.0] * len(vocabulary.tokens)
        self.concept_weights = HierarchicalSpikingLanguageModel._random_head(
            rng,
            len(self.concepts),
            hidden_size * 2,
        )
        self.concept_bias = [0.0] * len(self.concepts)
        self.time = 0.0
        self.replay: deque[tuple[Vector, int, int]] = deque(
            maxlen=replay_capacity,
        )
        self.replay_per_update = replay_per_update
        self.replay_rng = random.Random(seed + 3)

    def reset(self) -> None:
        self.working_memory.clear()
        self.reservoir.reset_state()
        self.time = 0.0

    def observe_token(self, token: str, *, learn: bool = False) -> list[SpikeEvent]:
        """Push one token event into persistent working memory."""

        token_ids = self.vocabulary.encode(token)
        spikes: list[SpikeEvent] = []
        for token_id in token_ids:
            spikes = self.reservoir.run(
                [SpikeEvent(self.time, token_id)],
                learn=learn,
                reset=False,
            )
            state = [0.0] * self.reservoir.hidden_size
            for spike in spikes:
                state[spike.neuron] += spike.magnitude
            self.working_memory.update(state)
            self.time += 1.0
        return spikes

    @property
    def working_memory_size(self) -> int:
        return len(self.working_memory.state)

    def observe(self, text: str, *, learn: bool = False) -> None:
        for token in self.vocabulary.tokenize(text):
            self.observe_token(token, learn=learn)

    def _scores(
        self,
        head: list[Vector],
        bias: Vector,
        state: Vector | None = None,
    ) -> Vector:
        state = self.working_memory.state if state is None else state
        return [
            dot(weights, state) + value
            for weights, value in zip(head, bias)
        ]

    def predict_concept(self) -> str:
        scores = self._scores(self.concept_weights, self.concept_bias)
        return self.concepts[max(range(len(scores)), key=scores.__getitem__)]

    def predict_next_token(self) -> str:
        scores = self._scores(self.token_weights, self.token_bias)
        return self.vocabulary.tokens[max(range(len(scores)), key=scores.__getitem__)]

    def learn_example(
        self,
        context: str,
        next_token: str,
        concept: str,
        *,
        learning_rate: float = 0.35,
    ) -> None:
        self.reset()
        self.observe(context, learn=True)
        token_id = self.vocabulary.to_id.get(next_token.lower())
        concept_id = self.concept_to_id.get(concept)
        if token_id is None or concept_id is None:
            raise ValueError("training example contains an unknown target")
        state = self.working_memory.state
        self._update_from_state(
            state,
            token_id,
            concept_id,
            learning_rate=learning_rate,
        )

    def _update_from_state(
        self,
        state: Vector,
        token_id: int,
        concept_id: int,
        *,
        learning_rate: float,
    ) -> None:
        token_probabilities = softmax(
            self._scores(self.token_weights, self.token_bias, state)
        )
        concept_probabilities = softmax(
            self._scores(self.concept_weights, self.concept_bias, state)
        )
        for output, probability in enumerate(token_probabilities):
            error = (1.0 if output == token_id else 0.0) - probability
            for feature, value in enumerate(state):
                self.token_weights[output][feature] += learning_rate * error * value
            self.token_bias[output] += learning_rate * error
        for output, probability in enumerate(concept_probabilities):
            error = (1.0 if output == concept_id else 0.0) - probability
            for feature, value in enumerate(state):
                self.concept_weights[output][feature] += learning_rate * error * value
            self.concept_bias[output] += learning_rate * error

    def learn_corpus_incremental(
        self,
        corpus: str,
        *,
        concept_for_token: dict[str, str],
        epochs: int = 3,
        learning_rate: float = 0.35,
        plasticity_rate: float = 0.0,
        progress: Callable[[int, int], None] | None = None,
    ) -> None:
        """Train once per token while preserving the event-driven state."""

        tokens = self.vocabulary.tokenize(corpus)
        if len(tokens) < 2:
            raise ValueError("corpus must contain at least two tokens")
        total = max(1, (len(tokens) - 1) * epochs)
        completed = 0

        for _ in range(epochs):
            self.reset()
            for position in range(len(tokens) - 1):
                self.observe_token(tokens[position], learn=plasticity_rate > 0.0)
                target_id = self.vocabulary.to_id.get(tokens[position + 1])
                concept_id = self.concept_to_id.get(
                    concept_for_token.get(tokens[position + 1], "other")
                )
                if target_id is None or concept_id is None:
                    raise ValueError("corpus target is outside the model vocabulary")
                state = self.working_memory.state[:]
                self._update_from_state(
                    state,
                    target_id,
                    concept_id,
                    learning_rate=learning_rate,
                )
                for replay_state, replay_target, replay_concept in self.replay_rng.sample(
                    list(self.replay),
                    min(self.replay_per_update, len(self.replay)),
                ):
                    self._update_from_state(
                        replay_state,
                        replay_target,
                        replay_concept,
                        learning_rate=learning_rate * 0.5,
                    )
                self.replay.append((state, target_id, concept_id))
                completed += 1
                if progress:
                    progress(completed, total)
            self.working_memory.consolidate_recent()

    def evaluate_text(
        self,
        text: str,
        *,
        concept_for_token: dict[str, str] | None = None,
        top_k: int = 3,
    ) -> dict[str, float]:
        """Evaluate a token stream without rebuilding prefixes."""

        tokens = self.vocabulary.tokenize(text)
        if len(tokens) < 2:
            raise ValueError("evaluation text must contain at least two tokens")
        self.reset()
        total_loss = 0.0
        correct = 0
        top_k_correct = 0
        concept_correct = 0
        concept_total = 0
        unknown_targets = 0

        for position in range(len(tokens) - 1):
            self.observe_token(tokens[position])
            target_id = self.vocabulary.to_id.get(tokens[position + 1], 0)
            if target_id == 0:
                unknown_targets += 1
            probabilities = softmax(self._scores(self.token_weights, self.token_bias))
            total_loss -= math.log(max(probabilities[target_id], 1e-12))
            ranked = sorted(
                range(len(probabilities)),
                key=probabilities.__getitem__,
                reverse=True,
            )
            correct += int(ranked[0] == target_id)
            top_k_correct += int(target_id in ranked[:top_k])
            if concept_for_token is not None:
                expected = concept_for_token.get(tokens[position + 1], "other")
                if expected in self.concept_to_id:
                    concept_total += 1
                    concept_correct += int(self.predict_concept() == expected)

        count = len(tokens) - 1
        return {
            "token_accuracy": correct / count,
            "top_k_accuracy": top_k_correct / count,
            "cross_entropy": total_loss / count,
            "perplexity": math.exp(total_loss / count),
            "oov_rate": unknown_targets / count,
            "concept_accuracy": (
                concept_correct / concept_total if concept_total else 0.0
            ),
            "concept_examples": float(concept_total),
        }

    def learn_corpus(
        self,
        corpus: str,
        *,
        concept_for_token: dict[str, str],
        epochs: int = 3,
        learning_rate: float = 0.35,
    ) -> None:
        tokens = self.vocabulary.tokenize(corpus)
        examples = [
            (
                " ".join(tokens[:position]),
                tokens[position],
                concept_for_token.get(tokens[position], "other"),
            )
            for position in range(1, len(tokens))
        ]
        for _ in range(epochs):
            for context, next_token, concept in examples:
                self.learn_example(
                    context,
                    next_token,
                    concept,
                    learning_rate=learning_rate,
                )

    def generate(self, prompt: str, *, length: int = 20) -> str:
        self.reset()
        self.observe(prompt)
        generated = prompt.strip()
        for _ in range(length):
            token = self.predict_next_token()
            generated = f"{generated} {token}".strip()
            self.observe_token(token)
        return generated

    def respond(
        self,
        prompt: str,
        memory: LayeredMemory,
        *,
        length: int = 20,
    ) -> ModelResponse:
        memories = memory.retrieve(prompt)
        context = f"{prompt} " + " ".join(
            result.text for result in memories[:2]
        )
        self.reset()
        self.observe(context)
        generated = context.strip()
        for _ in range(length):
            token = self.predict_next_token()
            generated = f"{generated} {token}".strip()
            self.observe_token(token)
        return ModelResponse(
            text=generated,
            concept=self.predict_concept(),
            memories=memories,
        )
