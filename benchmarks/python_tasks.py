"""Deterministic Python expression tasks with family-level holdouts."""

import random
from dataclasses import dataclass

Example = tuple[int, int, int]


@dataclass(frozen=True)
class Task:
    name: str
    description: str
    visible: tuple[Example, ...]
    hidden: tuple[Example, ...]


def tasks() -> tuple[tuple[Task, ...], tuple[Task, ...]]:
    # Each family owns its entire set of expression forms.
    families = (
        ("projection", (("first", "a", 1, 0, 0), ("second", "b", 0, 1, 0))),
        ("unadjusted", (("sum", "a + b", 1, 1, 0), ("difference", "a - b", 1, -1, 0))),
        ("shifted-sum", (
            ("increment", "one more than the sum of a and b", 1, 1, 1),
            ("decrement", "one less than the sum of a and b", 1, 1, -1),
        )),
        ("shifted-difference", (
            ("forward", "one more than a minus b", 1, -1, 1),
            ("reverse", "one less than b minus a", -1, 1, -1),
        )),
        ("shifted-projection", (
            ("first", "one less than a", 1, 0, -1),
            ("second", "one more than b", 0, 1, 1),
        )),
    )
    training = []
    evaluation = []
    for index, (family, specifications) in enumerate(families):
        rng = random.Random(7129 + index)
        for name, description, left, right, bias in specifications:
            inputs = ((0, 0), (3, -5), (-7, 2))
            hidden_inputs = tuple(
                (rng.choice((-1, 1)) * rng.randint(20, 99), rng.randint(-99, 99))
                for _ in range(12)
            )

            def examples(pairs: tuple[tuple[int, int], ...]) -> tuple[Example, ...]:
                return tuple((a, b, left * a + right * b + bias) for a, b in pairs)

            task = Task(f"{family}/{name}", description, examples(inputs), examples(hidden_inputs))
            (training if index < 2 else evaluation).append(task)
    return tuple(training), tuple(evaluation)
