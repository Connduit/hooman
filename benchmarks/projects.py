"""Written project briefs and black-box CLI requirements."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Step:
    arguments: tuple[str, ...] = ()
    stdin: str = ""
    stdout: str = ""
    exit_code: int = 0


@dataclass(frozen=True)
class Requirement:
    name: str
    steps: tuple[Step, ...]


@dataclass(frozen=True)
class Project:
    name: str
    brief: str
    visible: tuple[Requirement, ...]
    hidden: tuple[Requirement, ...]


PROJECTS = {
    "larger-integer": Project(
        "larger-integer",
        "Write a Python CLI script in main.py. Read two integers, one per line from stdin, "
        "and print the larger integer followed by a newline. Print no prompts or other output.",
        (Requirement("examples", (Step(stdin="2\n9\n", stdout="9\n"), Step(stdin="12\n3\n", stdout="12\n"))),),
        (
            Requirement("negative integers", (Step(stdin="-12\n-2\n", stdout="-2\n"),)),
            Requirement("ties", (Step(stdin="7\n7\n", stdout="7\n"),)),
            Requirement("zero", (Step(stdin="0\n-4\n", stdout="0\n"),)),
        ),
    ),
    "expense-tracker": Project(
        "expense-tracker",
        """Build a Python 3.12 command-line expense tracker in main.py; you may add Python modules.
It must use only the standard library. The working directory is writable and persists
across invocations within each scenario. Use it to persist entries.

Commands:
- add CATEGORY AMOUNT: store a positive decimal expense with at most two fractional
  digits, print nothing, and exit 0. Invalid amounts exit 2 with no stdout and leave data unchanged.
- list: print entries in insertion order, one per line as CATEGORY<TAB>AMOUNT.
- totals: print totals sorted by category, one per line as CATEGORY<TAB>AMOUNT.
Every amount in output must have exactly two decimal places. Output nothing for an empty list
or empty totals. No headers or prompts.

Example: add food 1.25, then list in a separate invocation should print food followed by a tab
and 1.25 followed by a newline.""",
        (
            Requirement("example", (Step(("add", "food", "1.25")), Step(("list",), stdout="food\t1.25\n"))),
        ),
        (
            Requirement("empty store", (Step(("list",)), Step(("totals",)))),
            Requirement("persistence and order", (
                Step(("add", "travel", "3")),
                Step(("add", "food", "0.05")),
                Step(("list",), stdout="travel\t3.00\nfood\t0.05\n"),
            )),
            Requirement("exact totals", (
                Step(("add", "z", "0.10")),
                Step(("add", "z", "0.20")),
                Step(("add", "a", "9.99")),
                Step(("totals",), stdout="a\t9.99\nz\t0.30\n"),
            )),
            Requirement("invalid input preserves data", (
                Step(("add", "food", "1")),
                Step(("add", "food", "-1"), exit_code=2),
                Step(("add", "food", "1.001"), exit_code=2),
                Step(("add", "food", "NaN"), exit_code=2),
                Step(("add", "food", "0"), exit_code=2),
                Step(("list",), stdout="food\t1.00\n"),
            )),
        ),
    ),
}


def prompt(project: Project) -> str:
    return (
        f"{project.brief}\n\n"
        'Return only a JSON object mapping relative .py file paths to their full file contents. '
        'Include "main.py". Do not use Markdown fences.'
    )
