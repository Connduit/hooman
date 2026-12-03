"""Developmental stages and durable checkpoint management."""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .concept_language import (
    HierarchicalSpikingLanguageModel,
    HybridSubwordVocabulary,
    LanguageExample,
    WordVocabulary,
)
from .layered_memory import (
    AdaptiveFact,
    AdaptiveMemory,
    Document,
    EpisodicMemory,
    ExternalMemory,
    LayeredMemory,
    StableKnowledge,
)


@dataclass(frozen=True)
class StageConfig:
    name: str
    epochs: int
    replay_capacity: int
    replay_per_update: int
    plasticity_rate: float


STAGES = {
    "baby": StageConfig("baby", 2, 32, 1, 0.005),
    "adolescent": StageConfig("adolescent", 5, 128, 2, 0.002),
    "adult": StageConfig("adult", 10, 256, 4, 0.0005),
}
CHECKPOINT_VERSION = 2


def vocabulary_from_tokens(tokens: list[str]) -> WordVocabulary:
    vocabulary = WordVocabulary.__new__(WordVocabulary)
    vocabulary.tokens = list(tokens)
    vocabulary.to_id = {token: index for index, token in enumerate(tokens)}
    return vocabulary


def _memory_to_dict(memory: LayeredMemory) -> dict[str, Any]:
    return {
        "stable": memory.stable._facts,
        "adaptive": {
            key: asdict(fact) for key, fact in memory.adaptive._facts.items()
        },
        "episodic": [asdict(episode) for episode in memory.episodic._episodes],
        "external": [asdict(document) for document in memory.external._documents],
    }


def _memory_from_dict(data: dict[str, Any]) -> LayeredMemory:
    adaptive = AdaptiveMemory()
    for key, fact in data.get("adaptive", {}).items():
        adaptive._facts[key] = AdaptiveFact(**fact)
    episodic = EpisodicMemory()
    for episode in data.get("episodic", []):
        episodic.remember(episode["text"], importance=episode["importance"])
    external = ExternalMemory(
        Document(**document) for document in data.get("external", [])
    )
    return LayeredMemory(
        stable=StableKnowledge(data.get("stable", {})),
        adaptive=adaptive,
        episodic=episodic,
        external=external,
    )


def save_checkpoint(
    path: str | Path,
    model: HierarchicalSpikingLanguageModel,
    memory: LayeredMemory,
    *,
    stage: str,
    metrics: dict[str, float] | None = None,
    training_step: int = 0,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Persist all state required to resume a developmental stage."""

    state = model.snapshot()
    payload = {
        "format_version": CHECKPOINT_VERSION,
        "stage": stage,
        "metrics": metrics or {},
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "training_step": training_step,
            **(metadata or {}),
        },
        "model": {
            "tokens": model.vocabulary.tokens,
            "base_words": sorted(
                getattr(model.vocabulary, "base_words", set())
            ),
            "concepts": model.concepts,
            "hidden_size": len(model.reservoir.membrane),
            "replay_capacity": model.language_replay.maxlen or 0,
            "replay_per_update": model.replay_per_update,
            "state": state,
            "replay": [asdict(example) for example in model.language_replay],
        },
        "memory": _memory_to_dict(memory),
    }
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(destination)


def load_checkpoint(
    path: str | Path,
) -> tuple[HierarchicalSpikingLanguageModel, LayeredMemory, dict[str, Any]]:
    """Restore a model, all memory layers, and checkpoint metadata."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("format_version") not in (1, CHECKPOINT_VERSION):
        raise ValueError(
            f"unsupported checkpoint version: {payload.get('format_version')}"
        )
    if not {"model", "memory", "stage"}.issubset(payload):
        raise ValueError("checkpoint is missing model, memory, or stage data")
    model_data = payload["model"]
    if "base_words" in model_data:
        vocabulary = HybridSubwordVocabulary.__new__(HybridSubwordVocabulary)
        vocabulary.tokens = list(model_data["tokens"])
        vocabulary.to_id = {
            token: index for index, token in enumerate(vocabulary.tokens)
        }
        vocabulary.base_words = set(model_data["base_words"])
    else:
        vocabulary = vocabulary_from_tokens(model_data["tokens"])
    model = HierarchicalSpikingLanguageModel(
        vocabulary,
        model_data["concepts"],
        hidden_size=model_data["hidden_size"],
        replay_capacity=model_data["replay_capacity"],
        replay_per_update=model_data["replay_per_update"],
    )
    model.restore(model_data["state"])
    for example in model_data.get("replay", []):
        model.language_replay.append(LanguageExample(**example))
    return model, _memory_from_dict(payload["memory"]), payload


class CheckpointManager:
    """Durable checkpoint API for developmental training workflows."""

    def __init__(self, directory: str | Path = "checkpoints") -> None:
        self.directory = Path(directory)

    def path_for(self, name: str) -> Path:
        if not name.endswith(".json"):
            name += ".json"
        return self.directory / name

    def save(
        self,
        name: str,
        model: HierarchicalSpikingLanguageModel,
        memory: LayeredMemory,
        *,
        stage: str,
        metrics: dict[str, float] | None = None,
        training_step: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        path = self.path_for(name)
        save_checkpoint(
            path,
            model,
            memory,
            stage=stage,
            metrics=metrics,
            training_step=training_step,
            metadata=metadata,
        )
        return path

    def load(
        self,
        name: str,
    ) -> tuple[HierarchicalSpikingLanguageModel, LayeredMemory, dict[str, Any]]:
        return load_checkpoint(self.path_for(name))

    def inspect(self, name: str) -> dict[str, Any]:
        payload = json.loads(self.path_for(name).read_text(encoding="utf-8"))
        if payload.get("format_version") not in (1, CHECKPOINT_VERSION):
            raise ValueError("unsupported checkpoint version")
        model = payload["model"]
        return {
            "stage": payload["stage"],
            "format_version": payload["format_version"],
            "metrics": payload.get("metrics", {}),
            "metadata": payload.get("metadata", {}),
            "vocabulary_size": len(model["tokens"]),
            "hidden_size": model["hidden_size"],
            "replay_size": len(model.get("replay", [])),
        }


def make_new_model(
    corpus: str,
    *,
    hidden_size: int,
    config: StageConfig,
) -> HierarchicalSpikingLanguageModel:
    vocabulary = HybridSubwordVocabulary(corpus)
    return HierarchicalSpikingLanguageModel(
        vocabulary,
        ["equipment", "state", "action", "other"],
        hidden_size=hidden_size,
        replay_capacity=config.replay_capacity,
        replay_per_update=config.replay_per_update,
    )
