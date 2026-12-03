"""Tasks and a small synthesis grammar for complete Python scripts."""

from collections.abc import Iterator
from dataclasses import dataclass

from models.competition import Candidate

Example = tuple[str, str]


@dataclass(frozen=True)
class ProgramTask:
    name: str
    prompt: str
    visible: tuple[Example, ...]
    hidden: tuple[Example, ...]


TASKS = (
    ProgramTask(
        "hello_world",
        "Write a Python script that prints Hello, world! followed by a newline.",
        (("", "Hello, world!\n"),),
        (("unused input\n", "Hello, world!\n"),),
    ),
    ProgramTask(
        "greet_name",
        "Read a name on one line and print Hello, NAME! followed by a newline.",
        (("Ada\n", "Hello, Ada!\n"), ("Grace\n", "Hello, Grace!\n")),
        (
            ("Linus\n", "Hello, Linus!\n"),
            ("Mary Jane\n", "Hello, Mary Jane!\n"),
            ("Zoë\n", "Hello, Zoë!\n"),
            ("\n", "Hello, !\n"),
        ),
    ),
    ProgramTask(
        "larger_integer",
        "Read two integers, one per line, and print the larger integer.",
        (("2\n9\n", "9\n"), ("12\n3\n", "12\n")),
        (
            ("-12\n-2\n", "-2\n"),
            ("-2\n-12\n", "-2\n"),
            ("7\n7\n", "7\n"),
            ("0\n-4\n", "0\n"),
        ),
    ),
)


def programs(*, prompt_cues: bool = False) -> Iterator[Candidate[str]]:
    """Compose input bindings, output expressions, and a standalone print."""
    output_intents = {
        "a if a < b else b": "smaller-output",
        "a if a >= b else b": "larger-output",
    }
    for setup, cues, outputs in (
        ("", (), (repr("Hello"), repr("Hello, world!"))),
        (
            "name = input()\n",
            ("read-text",),
            ("name", 'f"Hello, {name}!"'),
        ),
        (
            "a = int(input())\nb = int(input())\n",
            ("read-integers",),
            ("a", "b", "a if a < b else b", "a if a >= b else b"),
        ),
    ):
        for output in outputs:
            output_cue = "compare" if " if " in output else "direct-output"
            tags = (*cues, output_cue)
            if prompt_cues and output in output_intents:
                tags = (*tags, output_intents[output])
            yield Candidate(f"{setup}print({output})\n", tags)
