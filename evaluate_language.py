"""Score a frozen or adapting language model against external JSONL instructions."""

import argparse
import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from models.language import GroundedLanguage, Move
from models.spiking_language import SpikingLanguage
from train_language import (
    TRAINING_MOVES,
    World,
    command_events,
    demonstrate,
    train_initial_language,
)

GROUPS = ("unseen_combination", "unseen_phrasing", "new_word")
OUTCOMES = ("correct", "wrong", "abstained")


@dataclass(frozen=True)
class Case:
    group: str
    instruction: str
    scene: dict[str, str]
    expected: Move
    feedback: bool = False


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def load_cases(path: Path) -> list[Case]:
    cases = []
    seen = {normalize(text) for text, _ in TRAINING_MOVES}
    fixtures = World({}).fixtures
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                case = Case(
                    row["group"],
                    row["instruction"],
                    row["scene"],
                    Move(**row["expected"]),
                    row.get("feedback", False),
                )
                if case.group not in GROUPS:
                    raise ValueError(f"unknown group {case.group!r}")
                if not isinstance(case.instruction, str) or not case.instruction.strip():
                    raise ValueError("instruction must be nonempty text")
                if not isinstance(case.scene, dict) or not all(
                    isinstance(item, str) and location in fixtures
                    for item, location in case.scene.items()
                ):
                    raise ValueError("scene must map objects to known fixtures")
                if not all(isinstance(value, str) and value for value in (
                    case.expected.item, case.expected.source, case.expected.destination
                )):
                    raise ValueError("expected move fields must be nonempty strings")
                if not World(case.scene.copy()).apply(case.expected):
                    raise ValueError("expected move is invalid in the starting scene")
                if type(case.feedback) is not bool or (case.feedback and case.group != "new_word"):
                    raise ValueError("feedback is only allowed in the new_word group")
                if case.feedback and len(case.instruction.split()) != 9:
                    raise ValueError("feedback requires the nine-word teaching template")
                key = normalize(case.instruction)
                if key in seen:
                    raise ValueError("instruction repeats a training or evaluation example")
                seen.add(key)
                cases.append(case)
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
    if not cases:
        raise ValueError(f"{path}: no evaluation cases")
    return cases


def evaluate(
    cases: list[Case],
    initial_model: GroundedLanguage | SpikingLanguage | None = None,
    interval_ms: int = 60,
) -> None:
    frozen, _ = train_initial_language(initial_model)
    online_models: dict[str, GroundedLanguage | SpikingLanguage] = {}
    taught_items: set[str] = set()
    results: dict[str, Counter[str]] = {}
    for case in cases:
        if case.group == "new_word":
            item = case.expected.item
            if item not in online_models:
                online_models[item] = deepcopy(frozen)
            model = online_models[item]
            phase = "after feedback" if item in taught_items else "before feedback"
            group = f"new_word ({phase})"
        else:
            model = frozen
            group = case.group

        action = model.interpret(command_events(case.instruction, interval_ms))
        world = World(case.scene.copy())
        if action is None:
            outcome = "abstained"
        elif world.apply(action) and action == case.expected and (
            world.locations[case.expected.item] == case.expected.destination
        ):
            outcome = "correct"
        else:
            outcome = "wrong"
        results.setdefault(group, Counter())[outcome] += 1
        print(f"{group} | {outcome} | {case.instruction}")

        if case.feedback:
            demonstrate(model, World(case.scene.copy()), case.instruction, case.expected)
            taught_items.add(case.expected.item)

    print("\nResults")
    for group, counts in results.items():
        total = sum(counts.values())
        breakdown = ", ".join(f"{counts[outcome]} {outcome}" for outcome in OUTCOMES)
        print(f"{group}: {counts['correct'] / total:.1%} accuracy ({breakdown}; {total} total)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="JSONL file of evaluation instructions")
    parser.add_argument("--model", choices=("symbolic", "spiking", "both"), default="symbolic")
    parser.add_argument("--word-interval-ms", type=int, default=60)
    args = parser.parse_args()
    minimum_interval = 1 if args.model == "symbolic" else SpikingLanguage.BURST_OFFSETS_MS[-1] + 1
    if args.word_interval_ms < minimum_interval:
        parser.error(f"word interval must be at least {minimum_interval} ms")
    try:
        cases = load_cases(args.dataset)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.model in ("symbolic", "both"):
        if args.model == "both":
            print("Symbolic baseline")
        evaluate(cases, interval_ms=args.word_interval_ms)
    if args.model in ("spiking", "both"):
        print("\nBurst-driven model")
        evaluate(cases, SpikingLanguage(), args.word_interval_ms)


if __name__ == "__main__":
    main()
