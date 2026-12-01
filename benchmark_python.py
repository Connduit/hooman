"""Compare feedback-guided search and external models on Python expressions."""

import argparse
import ast
import json
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

from benchmarks.python_expressions import compile_expression, passes
from benchmarks.python_tasks import Task, tasks
from models.competition import Competition
from train_reasoning import expressions

SHARED = tuple(expressions())
ALLOWED = {ast.dump(ast.parse(candidate.value, mode="eval").body) for candidate in SHARED}
EVALUATORS = {candidate.value: compile_expression(candidate.value, ALLOWED) for candidate in SHARED}


@dataclass(frozen=True)
class Result:
    task: str
    attempts: int
    invalid: int
    accepted: bool
    hidden_pass: bool
    transcript: tuple[dict[str, str], ...] = ()


def run_internal(
    model: Competition, task: Task, budget: int, learn: bool,
) -> Result:
    result = model.search(
        SHARED,
        lambda expression: passes(EVALUATORS[expression], task.visible),
        budget=budget,
        learn=learn,
    )
    return Result(
        task.name, result.attempts, 0, result.choice is not None,
        result.choice is not None and passes(EVALUATORS[result.choice.value], task.hidden),
    )


def prompt_for(task: Task, track: str, budget: int) -> str:
    rules = (
        "Return a, b, or 1; two of those atoms joined with + or -; "
        "or a two-atom expression followed by + 1 or - 1 with the first operation grouped."
        if track == "shared" else
        "Use a single integer expression with a, b, integer literals up to magnitude 1000, "
        "unary +/- and binary +, -, *, //, %, abs(x), min(x,y), max(x,y), "
        "or a conditional expression with a single comparison."
    )
    return (
        f"Write a Python expression that returns {task.description}.\n"
        f"Visible examples as (a, b, expected): {task.visible}\n"
        f"{rules}\n"
        f"You have {budget} attempts. Return one expression on one line with no code fence. "
        "Use no tools. You will receive only visible-test feedback."
    )


def run_external(task: Task, budget: int, track: str) -> Result:
    allowed = ALLOWED if track == "shared" else None
    prompt = prompt_for(task, track, budget)
    transcript = []
    invalid = 0
    while len(transcript) < budget:
        print(f"\nTask {task.name} · Attempt {len(transcript) + 1}/{budget}\n{prompt}")
        answer = input("Model expression: ")
        try:
            evaluate = compile_expression(answer, allowed)
        except ValueError:
            invalid += 1
            feedback = "Invalid expression for this track."
        else:
            feedback = "Passed visible examples." if passes(evaluate, task.visible) else "Failed visible examples."
        transcript.append({"prompt": prompt, "answer": answer, "feedback": feedback})
        if feedback == "Passed visible examples.":
            print(feedback)
            return Result(task.name, len(transcript), invalid, True, passes(evaluate, task.hidden), tuple(transcript))
        prompt = f"{feedback} Try a different expression under the same rules."
    return Result(task.name, len(transcript), invalid, False, False, tuple(transcript))


def summarize(name: str, results: list[Result]) -> None:
    solved = [result for result in results if result.hidden_pass]
    accepted = sum(result.accepted for result in results)
    attempts = sum(result.attempts for result in results)
    invalid = sum(result.invalid for result in results)
    print(
        f"{name}: {len(solved)}/{len(results)} hidden passes, "
        f"{accepted} visible passes, {attempts} attempts, {invalid} invalid answers"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--external-model", help="exact model name for a manual external run")
    parser.add_argument("--track", choices=("shared", "broader"), default="shared")
    parser.add_argument("--report", type=Path, help="write per-task results and external transcript as JSON")
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error("budget must be positive")
    if args.track != "shared" and not args.external_model:
        parser.error("the broader expression track requires --external-model")

    training, evaluation = tasks()
    if args.external_model:
        print("Start a fresh conversation for each task. Paste follow-ups into that task's conversation.")
        try:
            results = {args.external_model: [
                run_external(task, args.budget, args.track) for task in evaluation
            ]}
        except EOFError:
            parser.exit(1, "\nExternal run ended before all answers were received.\n")
    else:
        trained = Competition()
        for task in training:
            run_internal(trained, task, args.budget, learn=True)
        results = {}
        for name, model, learn in (
            ("fixed-order", Competition(), False),
            ("frozen-ranking", deepcopy(trained), False),
            ("online-ranking", deepcopy(trained), True),
        ):
            results[name] = [run_internal(model, task, args.budget, learn) for task in evaluation]

    for name, scores in results.items():
        summarize(name, scores)
    if args.report:
        payload = {
            "suite": "python-expressions-v1",
            "track": args.track,
            "budget_per_task": args.budget,
            "external_tools_allowed": False,
            "models": {name: [asdict(result) for result in scores] for name, scores in results.items()},
        }
        args.report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
