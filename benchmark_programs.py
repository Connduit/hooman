"""Synthesize and score runnable Python scripts on stdin/stdout tasks."""

import argparse
from pathlib import Path
import subprocess
import sys

from benchmarks.python_programs import Example, TASKS, programs
from models.competition import Competition
from models.spiking_competition import SpikingCompetition


def passes(source: str, examples: tuple[Example, ...]) -> bool:
    """Run repository-generated candidates only, using the current Python interpreter."""
    for stdin, expected in examples:
        try:
            result = subprocess.run(
                [sys.executable, "-I", "-S", "-X", "utf8", "-c", source],
                input=stdin.encode("utf-8"),
                capture_output=True,
                timeout=2,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False
        if result.returncode != 0 or result.stdout != expected.encode("utf-8"):
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="where to write passing scripts")
    parser.add_argument("--budget", type=int, default=12, help="maximum candidates per task")
    parser.add_argument("--selector", choices=("online", "fixed", "spiking"), default="online")
    args = parser.parse_args()
    if args.budget <= 0:
        parser.error("budget must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        path = args.output_dir / f"{task.name}.py"
        if path.exists() or path.is_symlink():
            parser.error(f"output file already exists: {path}")

    selector = SpikingCompetition() if args.selector == "spiking" else Competition()
    solved = 0
    for task in TASKS:
        print(f"\n{task.prompt}")
        def verify(source: str) -> bool:
            return passes(source, task.visible)

        if isinstance(selector, SpikingCompetition):
            result = selector.search(programs(), verify, budget=args.budget)
            activity = selector.activity
            print(
                f"Spiking activity: {activity.cue_spikes} cue spikes, "
                f"{activity.synaptic_deliveries} synaptic deliveries, "
                f"{activity.candidate_spikes} candidate spikes, "
                f"{activity.inhibitory_spikes} inhibitory spikes, "
                f"{activity.simulated_ms} ms simulated"
            )
        else:
            result = selector.search(
                programs(), verify, budget=args.budget, learn=args.selector == "online",
            )
        if result.choice is None:
            print(f"{task.name}: no visible pass after {result.attempts} attempts")
            continue
        source = result.choice.value
        if not passes(source, task.hidden):
            print(f"{task.name}: failed hidden tests after {result.attempts} attempts")
            continue
        path = args.output_dir / f"{task.name}.py"
        with path.open("x", encoding="utf-8", newline="\n") as file:
            file.write(source)
        solved += 1
        print(f"{task.name}: passed hidden tests after {result.attempts} attempts")
        print(f"Wrote {path}")
    print(f"\nPrograms passing hidden tests: {solved}/{len(TASKS)}")
    if solved != len(TASKS):
        sys.exit(1)


if __name__ == "__main__":
    main()
