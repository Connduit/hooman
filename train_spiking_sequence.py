"""Teach a connector and execute an unseen sequence of spoken-style commands."""

from models.language import Move, Signal
from models.spiking_language import SpikingLanguage
from train_language import World, command_events, train_initial_language


def train_sequence() -> SpikingLanguage:
    model = SpikingLanguage()
    train_initial_language(model)
    # Supply aligned feedback for a move followed by the continuation cue.
    model.observe(
        "move the plate from the shelf to the cabinet then".split(),
        (
            Signal("move"), Signal("skip"), Signal("object", "plate"),
            Signal("from"), Signal("skip"), Signal("location", "shelf"),
            Signal("to"), Signal("skip"), Signal("location", "cabinet"),
            Signal("continue"),
        ),
    )
    return model


def main() -> None:
    model = train_sequence()
    sentence = (
        "move the mug from the table to the cabinet then "
        "move the bowl from the cabinet to the shelf then "
        "move the plate from the cabinet to the table"
    )
    expected = [
        Move("mug", "table", "cabinet"),
        Move("bowl", "cabinet", "shelf"),
        Move("plate", "cabinet", "table"),
    ]
    moves = model.interpret_sequence(command_events(sentence))
    if moves != expected:
        raise SystemExit(f"Sequence decoded incorrectly: {moves}")
    world = World({"mug": "table", "bowl": "cabinet", "plate": "cabinet"})
    for move in moves:
        if not world.apply(move):
            raise SystemExit(f"Invalid action: {move}")
    print(f"Decoded {len(sentence.split())} word bursts into {len(moves)} moves.")
    print(f"Final scene: {world.locations}")


if __name__ == "__main__":
    main()
