"""Create leakage-resistant train/validation/test text splits."""

from __future__ import annotations

import argparse
import random
from pathlib import Path


def split_lines(
    text: str,
    *,
    seed: int = 7,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> tuple[str, str, str]:
    lines = list(dict.fromkeys(line.strip() for line in text.splitlines() if line.strip()))
    if len(lines) < 3:
        raise ValueError("source corpus needs at least three non-empty unique lines")
    rng = random.Random(seed)
    rng.shuffle(lines)
    test_count = max(1, round(len(lines) * test_ratio))
    validation_count = max(1, round(len(lines) * validation_ratio))
    if test_count + validation_count >= len(lines):
        raise ValueError("validation and test ratios leave no training data")
    test = lines[:test_count]
    validation = lines[test_count:test_count + validation_count]
    train = lines[test_count + validation_count:]
    return "\n".join(train), "\n".join(validation), "\n".join(test)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/real"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    args = parser.parse_args()

    train, validation, test = split_lines(
        args.source.read_text(encoding="utf-8"),
        seed=args.seed,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "train.txt").write_text(train + "\n", encoding="utf-8")
    (args.output / "validation.txt").write_text(validation + "\n", encoding="utf-8")
    (args.output / "test.txt").write_text(test + "\n", encoding="utf-8")
    print(f"train_lines={len(train.splitlines())}")
    print(f"validation_lines={len(validation.splitlines())}")
    print(f"test_lines={len(test.splitlines())}")
    print(f"output={args.output}")


if __name__ == "__main__":
    main()
