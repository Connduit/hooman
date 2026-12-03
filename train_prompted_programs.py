"""Test whether a written request changes Hooman's first program choice."""

from benchmark_programs import passes
from benchmarks.python_programs import programs
from models.prompted_competition import PromptedCompetition


def train_selector() -> PromptedCompetition:
    selector = PromptedCompetition()
    selector.teach("integer integers", "read-integers", 0.25)
    selector.teach("larger greater maximum", "larger-output", 0.55)
    selector.teach("smaller lesser minimum", "smaller-output", 0.55)
    return selector


def main() -> None:
    selector = train_selector()
    pool = tuple(programs(prompt_cues=True))
    cases = (
        ("Read two integers and print the larger one.", max),
        ("Read two integers and print the smaller one.", min),
        ("Given a pair, output whichever number is greater.", max),
        ("Of the supplied values, output the lesser one.", min),
    )
    for prompt, oracle in cases:
        tried: list[str] = []

        def verify(source: str) -> bool:
            tried.append(source)
            # Check the first proposal only after the race has picked it.
            return passes(source, (("8\n-3\n", f"{oracle(8, -3)}\n"),))

        result = selector.search(prompt, pool, verify, budget=1, learn=False)
        hidden = tuple(
            (f"{a}\n{b}\n", f"{oracle(a, b)}\n")
            for a, b in ((-11, -2), (3, 3), (-4, 9))
        )
        if result.choice is None or not passes(result.choice.value, hidden):
            raise SystemExit(f"First proposal failed: {prompt} | {tried}")
        print(f"{prompt} → {result.choice.value.splitlines()[-1]}")

    link = ("larger", "larger-output")
    before = selector.weights[link]
    rejected = selector.search(cases[0][0], pool, lambda _: False, budget=1)
    if rejected.attempts != 1 or selector.weights[link] >= before:
        raise SystemExit("Expected rejection to weaken the tried program's active connection.")
    print(f"Rejection feedback weakened the larger-output link: {before:.2f} → {selector.weights[link]:.2f}")


if __name__ == "__main__":
    main()
