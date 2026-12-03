"""Run a reproducible spiking-vs-dense language experiment.

This harness trains only on train.txt, selects the best spiking checkpoint on
validation.txt, evaluates once on test.txt, and reports a simple dense
last-token baseline plus event sparsity.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from neuromorphic_ai.concept_language import (
    HierarchicalSpikingLanguageModel,
    HybridSubwordVocabulary,
    StreamingHierarchicalSpikingLanguageModel,
)
from neuromorphic_ai.baselines import (
    DenseOnlineLanguageModel,
    NGramBaseline,
    UnigramBaseline,
)
from neuromorphic_ai.event_driven import EventDrivenLIFReservoir, SpikeEvent


def read(path: Path) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if len(text.split()) < 2:
        raise ValueError(f"{path} must contain at least two words")
    return text


class RunTracker:
    """Persist live status and timestamped epoch records."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        self.status_path = directory / "status.json"
        self.records_path = directory / "epochs.jsonl"
        self.started = time.perf_counter()
        self.status: dict[str, object] = {}

    @staticmethod
    def now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def start(self, configuration: dict[str, object]) -> None:
        previous = self.read()
        if previous and previous.get("state") != "completed":
            print(
                "previous_run="
                f"{previous.get('state', 'unknown')} "
                f"last_epoch={previous.get('epoch', 0)} "
                f"last_update={previous.get('updated_utc', 'unknown')}"
            )
        self.status = {
            "state": "running",
            "phase": "starting",
            "epoch": 0,
            "progress_percent": 0,
            "started_utc": self.now(),
            **configuration,
        }
        self.write()
        self.record("started", self.status)

    def update(self, **fields: object) -> None:
        self.status.update(fields)
        self.status["updated_utc"] = self.now()
        self.status["elapsed_seconds"] = time.perf_counter() - self.started
        self.write()

    def record(self, event: str, fields: dict[str, object]) -> None:
        record = {
            "event": event,
            "timestamp_utc": self.now(),
            "elapsed_seconds": time.perf_counter() - self.started,
            **fields,
        }
        with self.records_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(record) + "\n")

    def finish(self, success: bool, **fields: object) -> None:
        self.update(state="completed" if success else "failed", **fields)
        self.record("completed" if success else "failed", self.status)

    def read(self) -> dict[str, object]:
        if not self.status_path.exists():
            return {}
        return json.loads(self.status_path.read_text(encoding="utf-8"))

    def write(self) -> None:
        temporary = self.status_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.status, indent=2), encoding="utf-8")
        temporary.replace(self.status_path)


class DenseLastTokenBaseline:
    """Small conventional baseline using dense next-token conditional counts."""

    def __init__(self, vocabulary: HybridSubwordVocabulary) -> None:
        self.vocabulary = vocabulary
        self.counts: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.totals: dict[int, int] = defaultdict(int)

    def train(self, text: str) -> None:
        tokens = self.vocabulary.encode(text)
        for previous, target in zip(tokens, tokens[1:]):
            self.counts[previous][target] += 1
            self.totals[previous] += 1

    def evaluate(self, text: str, top_k: int = 3) -> dict[str, float]:
        tokens = self.vocabulary.encode(text)
        if len(tokens) < 2:
            raise ValueError("baseline evaluation requires at least two tokens")
        correct = 0
        top_correct = 0
        loss = 0.0
        vocabulary_size = len(self.vocabulary.tokens)
        for previous, target in zip(tokens, tokens[1:]):
            total = self.totals.get(previous, 0) + vocabulary_size
            probabilities = [
                (self.counts[previous].get(index, 0) + 1) / total
                for index in range(vocabulary_size)
            ]
            ranked = sorted(
                range(vocabulary_size),
                key=probabilities.__getitem__,
                reverse=True,
            )
            correct += int(ranked[0] == target)
            top_correct += int(target in ranked[:top_k])
            loss -= math.log(probabilities[target])
        count = len(tokens) - 1
        return {
            "token_accuracy": correct / count,
            "top_k_accuracy": top_correct / count,
            "perplexity": math.exp(loss / count),
        }


def event_metrics(
    text: str,
    vocabulary: HybridSubwordVocabulary,
    *,
    hidden_size: int,
    seed: int = 7,
) -> dict[str, float]:
    token_ids = vocabulary.encode(text)
    events = [SpikeEvent(float(time), token_id) for time, token_id in enumerate(token_ids)]
    reservoir = EventDrivenLIFReservoir(len(vocabulary.tokens), hidden_size, seed=seed)
    output = reservoir.run(events)
    dense_updates = max(1, len(events) * hidden_size)
    return {
        "input_events": float(len(events)),
        "output_spikes": float(len(output)),
        "active_update_ratio": len(output) / dense_updates,
        "estimated_event_sparsity": 1.0 - len(output) / dense_updates,
        "input_synapses": float(len(reservoir.input_synapses)),
        "recurrent_synapses": float(len(reservoir.recurrent_synapses)),
    }


def continual_metrics(
    part_a: str,
    part_b: str,
    vocabulary: HybridSubwordVocabulary,
    *,
    hidden_size: int,
    replay_capacity: int,
    replay_per_update: int,
) -> dict[str, float]:
    model = HierarchicalSpikingLanguageModel(
        vocabulary,
        ["equipment", "state", "action", "other"],
        hidden_size=hidden_size,
        replay_capacity=replay_capacity,
        replay_per_update=replay_per_update,
    )
    model.learn_corpus(part_a, concept_for_token={}, epochs=1)
    before = model.evaluate_text(part_a)["perplexity"]
    model.learn_corpus(part_b, concept_for_token={}, epochs=1)
    return {
        "part_a_before": before,
        "part_a_after": model.evaluate_text(part_a)["perplexity"],
        "part_b_after": model.evaluate_text(part_b)["perplexity"],
    }


def print_metrics(name: str, metrics: dict[str, float]) -> None:
    print(
        f"{name}: "
        + " ".join(
            f"{key}={value:.4f}" for key, value in metrics.items()
        )
    )


def random_metrics(vocabulary_size: int, count: int) -> dict[str, float]:
    probability = 1.0 / vocabulary_size
    return {
        "token_accuracy": probability,
        "top_k_accuracy": min(3, vocabulary_size) * probability,
        "cross_entropy": -math.log(probability),
        "perplexity": float(vocabulary_size),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.35)
    parser.add_argument("--plasticity-rate", type=float, default=0.0)
    parser.add_argument("--replay-capacity", type=int, default=256)
    parser.add_argument("--replay-per-update", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("runs/serious_experiment"),
        help="Directory for live status and timestamped epoch records.",
    )
    parser.add_argument(
        "--incremental",
        action="store_true",
        help="Train with persistent token-by-token event state.",
    )
    parser.add_argument(
        "--continual-check",
        action="store_true",
        help="Train sequentially on two halves and report retention.",
    )
    args = parser.parse_args()

    train = read(args.train)
    validation = read(args.validation)
    test = read(args.test)
    concept_map = {}
    vocabulary = HybridSubwordVocabulary(train)
    tracker = RunTracker(args.run_dir)
    tracker.start(
        {
            "mode": "incremental" if args.incremental else "batch",
            "epochs_total": args.epochs,
            "hidden_size": args.hidden,
            "train_file": str(args.train),
            "validation_file": str(args.validation),
            "test_file": str(args.test),
        }
    )
    model_type = (
        StreamingHierarchicalSpikingLanguageModel
        if args.incremental
        else HierarchicalSpikingLanguageModel
    )
    model = model_type(
        vocabulary,
        ["equipment", "state", "action", "other"],
        hidden_size=args.hidden,
        replay_capacity=args.replay_capacity,
        replay_per_update=args.replay_per_update,
        seed=args.seed,
    )
    best_state = copy.deepcopy(model) if args.incremental else model.snapshot()
    best_validation = float("inf")
    stale_epochs = 0
    epochs_completed = 0
    started = time.perf_counter()
    print(
        f"[start] train_tokens={len(vocabulary.tokenize(train))} "
        f"vocabulary={len(vocabulary.tokens)} epochs={args.epochs}"
    )

    for epoch in range(1, args.epochs + 1):
        last_percent = -1

        def show_progress(completed: int, total: int) -> None:
            nonlocal last_percent
            percent = int(completed * 100 / total)
            bucket = percent // 5
            if bucket == last_percent:
                return
            last_percent = bucket
            tracker.update(
                phase="training",
                epoch=epoch,
                epochs_total=args.epochs,
                progress_percent=percent,
                examples_completed=completed,
                examples_total=total,
            )
            sys.stdout.write(
                f"\r[train] epoch {epoch}/{args.epochs} "
                f"{percent:3d}% ({completed}/{total})"
            )
            sys.stdout.flush()

        if args.incremental:
            model.learn_corpus_incremental(
                train,
                concept_for_token=concept_map,
                epochs=1,
                learning_rate=args.learning_rate,
                plasticity_rate=args.plasticity_rate,
                progress=show_progress,
            )
        else:
            model.learn_corpus(
                train,
                concept_for_token=concept_map,
                epochs=1,
                learning_rate=args.learning_rate,
                plasticity_rate=args.plasticity_rate,
                progress=show_progress,
            )
        print()
        print(f"[validate] epoch {epoch}/{args.epochs}")
        validation_metrics = model.evaluate_text(validation)
        epochs_completed = epoch
        improved = validation_metrics["perplexity"] < best_validation
        if improved:
            best_validation = validation_metrics["perplexity"]
            best_state = copy.deepcopy(model) if args.incremental else model.snapshot()
            print("  checkpoint=updated")
        else:
            print("  checkpoint=kept")
            stale_epochs += 1
        if improved:
            stale_epochs = 0
        print_metrics(f"epoch_{epoch:02d}_validation", validation_metrics)
        if stale_epochs >= args.patience:
            print(f"[early_stop] patience={args.patience}")
            break
        tracker.update(
            phase="validation",
            epoch=epoch,
            progress_percent=100,
            validation_metrics=validation_metrics,
            best_validation_perplexity=best_validation,
        )
        tracker.record(
            "epoch_completed",
            {
                "epoch": epoch,
                "validation_metrics": validation_metrics,
                "checkpoint_updated": validation_metrics["perplexity"] == best_validation,
            },
        )

    print("[test] restoring best validation checkpoint")
    if args.incremental:
        model = best_state
    else:
        model.restore(best_state)
    print(f"model_mode={'incremental' if args.incremental else 'batch'}")
    print_metrics("spiking_test", model.evaluate_text(test))
    print("[test] evaluating reference baselines")
    print_metrics(
        "random_baseline_test",
        random_metrics(len(vocabulary.tokens), len(vocabulary.tokenize(test))),
    )
    unigram = UnigramBaseline(vocabulary)
    unigram.train(train)
    print_metrics("unigram_baseline_test", unigram.evaluate(test))
    bigram = NGramBaseline(vocabulary, order=2)
    bigram.train(train)
    print_metrics("bigram_baseline_test", bigram.evaluate(test))
    trigram = NGramBaseline(vocabulary, order=3)
    trigram.train(train)
    print_metrics("trigram_baseline_test", trigram.evaluate(test))
    dense = DenseOnlineLanguageModel(vocabulary, context_size=8)
    dense.train(train, epochs=args.epochs)
    print_metrics("dense_online_baseline_test", dense.evaluate(test))
    print("[test] measuring event sparsity")
    print_metrics(
        "event_metrics",
        event_metrics(test, vocabulary, hidden_size=args.hidden, seed=args.seed),
    )
    print(f"selected_validation_perplexity={best_validation:.4f}")
    print(f"vocabulary_size={len(vocabulary.tokens)}")
    print(
        f"corpus_tokens=train:{len(vocabulary.tokenize(train))} "
        f"validation:{len(vocabulary.tokenize(validation))} "
        f"test:{len(vocabulary.tokenize(test))}"
    )
    print(f"test_context_tokens={len(vocabulary.tokenize(test))}")
    print(f"elapsed_seconds={time.perf_counter() - started:.2f}")
    tracker.finish(
        True,
        phase="finished",
        epoch=args.epochs,
        test_metrics=model.evaluate_text(test),
    )
    if args.continual_check:
        words = train.split()
        midpoint = max(2, len(words) // 2)
        print_metrics(
            "continual_metrics",
            continual_metrics(
                " ".join(words[:midpoint]),
                " ".join(words[midpoint:]),
                vocabulary,
                hidden_size=args.hidden,
                replay_capacity=args.replay_capacity,
                replay_per_update=args.replay_per_update,
            ),
        )


if __name__ == "__main__":
    main()
