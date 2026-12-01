"""Use one feedback-guided search mechanism for code and proof completion."""

from collections.abc import Iterator

from models.competition import Candidate, Competition
from models.program_state import ProgramState
from train_program_state import train_arithmetic

Example = tuple[int, int, int]


def expressions() -> Iterator[Candidate[str]]:
    """Combine inputs and operators within a small expression grammar."""
    atoms = ("a", "b", "1")
    yield from (Candidate(atom, ("direct", f"atom:{atom}")) for atom in atoms)
    for left in atoms:
        for right in atoms:
            for symbol in ("+", "-"):
                pair = f"{left} {symbol} {right}"
                yield Candidate(pair, ("one-step", f"operator:{symbol}"))
                for tail in ("+ 1", "- 1"):
                    yield Candidate(
                        f"({pair}) {tail}",
                        ("multi-step", f"operator:{symbol}", f"tail:{tail}"),
                    )


def fits(model: ProgramState, expression: str, examples: tuple[Example, ...]) -> bool:
    return all(
        model.predict(f"a = {a}\nb = {b}\nresult = {expression}", "result") == expected
        for a, b, expected in examples
    )


def proof_candidates(
    facts: tuple[tuple[str, str], ...], start: str, max_steps: int
) -> Iterator[Candidate[tuple[str, ...]]]:
    """Enumerate bounded equality chains without revisiting a term."""
    frontier = [(start,)]
    for _ in range(max_steps):
        next_frontier = []
        for path in frontier:
            for left, right in facts:
                if path[-1] == right:
                    left, right = right, left
                if path[-1] == left and right not in path:
                    extended = (*path, right)
                    cue = "one-step" if len(extended) == 2 else "multi-step"
                    yield Candidate(extended, (cue, f"proof:end:{right}"))
                    next_frontier.append(extended)
        frontier = next_frontier


def checks_proof(
    path: tuple[str, ...],
    facts: tuple[tuple[str, str], ...],
    start: str,
    goal: str,
) -> bool:
    equalities = {frozenset(pair) for pair in facts}
    return (
        len(path) >= 2
        and path[0] == start
        and path[-1] == goal
        and all(frozenset((left, right)) in equalities for left, right in zip(path, path[1:]))
    )


def main() -> None:
    search = Competition()
    model = ProgramState(train_arithmetic())
    visible = ((2, 4, 7), (-3, 8, 6), (5, -7, -1))
    held_out = ((0, 0, 1), (30, -12, 19), (-20, -25, -44), (6, 6, 13))
    completion = search.search(
        expressions(), lambda expression: fits(model, expression, visible), budget=57,
    )
    if completion.choice is None:
        raise SystemExit("No expression passed the visible examples.")
    expression = completion.choice.value
    if not fits(model, expression, held_out):
        raise SystemExit(f"Completion failed held-out cases: {expression}")
    print(f"Python completion: result = {expression} ({completion.attempts} attempts)")
    print(f"Held-out inputs passed: {len(held_out)}/{len(held_out)}")

    facts = (("alpha", "beta"), ("beta", "side"), ("beta", "gamma"), ("gamma", "delta"))
    proof = search.search(
        proof_candidates(facts, "alpha", max_steps=3),
        lambda path: checks_proof(path, facts, "alpha", "delta"),
        budget=8,
    )
    if proof.choice is None:
        raise SystemExit("No equality chain passed verification.")
    print(f"Verified equality chain: {' = '.join(proof.choice.value)} ({proof.attempts} attempts)")


if __name__ == "__main__":
    main()
