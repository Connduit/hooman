"""Teach words through demonstrations and test new commands in a toy world."""

from collections.abc import Iterator
from dataclasses import dataclass

from models.language import GroundedLanguage, Move, Signal
from models.spiking_language import SpikingLanguage


@dataclass
class World:
    locations: dict[str, str]
    fixtures: frozenset[str] = frozenset(("shelf", "table", "cabinet"))

    def apply(self, action: Move) -> bool:
        if (
            action.source == action.destination
            or self.locations.get(action.item) != action.source
            or action.destination not in self.fixtures
        ):
            return False
        self.locations[action.item] = action.destination
        return True


def demonstrate(model: GroundedLanguage | SpikingLanguage, world: World, sentence: str, move: Move) -> None:
    """Pair words with attention signals while a teacher performs a move."""
    words = sentence.split()
    signals = [
        Signal("move"),
        Signal("skip"),
        Signal("object", move.item),
        Signal("from"),
        Signal("skip"),
        Signal("location", move.source),
        Signal("to"),
        Signal("skip"),
        Signal("location", move.destination),
    ]
    if len(words) != len(signals):
        raise ValueError("demonstration must match the teaching template")
    if not world.apply(move):
        raise ValueError("demonstration cannot be performed in this scene")
    model.observe(words, signals)


def command_events(sentence: str, interval_ms: int = 60) -> Iterator[tuple[int, str]]:
    return ((index * interval_ms, word) for index, word in enumerate(sentence.split()))


TRAINING_MOVES = (
    ("move the mug from the shelf to the table", Move("mug", "shelf", "table")),
    ("move the bowl from the table to the cabinet", Move("bowl", "table", "cabinet")),
)


def train_initial_language(
    model: GroundedLanguage | SpikingLanguage | None = None,
) -> tuple[GroundedLanguage | SpikingLanguage, World]:
    if model is None:
        model = GroundedLanguage()
    world = World({"mug": "shelf", "bowl": "table"})
    for sentence, move in TRAINING_MOVES:
        demonstrate(model, world, sentence, move)
    return model, world


def main() -> None:
    model, world = train_initial_language()

    cases = (
        ("move the mug from the table to the cabinet", Move("mug", "table", "cabinet")),
        ("move the mug from the cabinet to the table", Move("mug", "cabinet", "table")),
        ("move the bowl from the cabinet to the shelf", Move("bowl", "cabinet", "shelf")),
    )
    successes = 0
    for sentence, expected in cases:
        action = model.interpret(command_events(sentence))
        executed = action is not None and world.apply(action)
        success = executed and action == expected and world.locations[expected.item] == expected.destination
        successes += success
        print(f"{sentence} → {'success' if success else 'failed'}")
    print(f"Novel commands executed correctly: {successes}/{len(cases)}")
    print(f"Final scene: {world.locations}")

    # Teach a new word during use and query it in a different command.
    world.locations["plate"] = "shelf"
    demonstrate(model, world, "move the plate from the shelf to the table", Move("plate", "shelf", "table"))
    action = model.interpret(command_events("move the plate from the table to the cabinet"))
    success = action == Move("plate", "table", "cabinet") and world.apply(action)
    print(f"New word used in a novel command: {'success' if success else 'failed'}")


if __name__ == "__main__":
    main()
