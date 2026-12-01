"""Train arithmetic online from Python outputs, then predict held-out program state."""

import operator
import random

from models.program_state import ArithmeticReadout, ProgramState


def train_arithmetic() -> ArithmeticReadout:
    model = ArithmeticReadout()
    random_source = random.Random(1)
    for _ in range(600):
        left = random_source.randint(-12, 12)
        right = random_source.randint(-12, 12)
        for symbol, oracle in (("+", operator.add), ("-", operator.sub)):
            model.learn(symbol, left, right, oracle(left, right))
    return model


def main() -> None:
    model = ProgramState(train_arithmetic())
    random_source = random.Random(2)
    correct = 0
    cases = 300
    for index in range(cases):
        initial = random_source.randint(15, 30) * random_source.choice((-1, 1))
        change = random_source.randint(15, 30) * random_source.choice((-1, 1))
        offset = random_source.randint(15, 30) * random_source.choice((-1, 1))
        source = f"start_{index}"
        result = f"total_{index}"
        program = (
            f"{source} = {initial}\n"
            f"{result} = {source} + {change}\n"
            f"{source} = {offset}\n"
            f"{result} = {result} - {source}\n"
        )
        correct += model.predict(program, result) == (initial + change) - offset
    print(f"Held-out program predictions: {correct}/{cases} correct")
    example = "x = 2\ny = x + 3\nx = 9"
    print(f"{example}\nPredicted y: {model.predict(example, 'y')}")


if __name__ == "__main__":
    main()
