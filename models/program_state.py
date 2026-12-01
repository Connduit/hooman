"""Learn arithmetic from signed spike counts and track Python assignments."""

import ast

OPERATORS = {ast.Add: "+", ast.Sub: "-"}
MAX_LITERAL = 1000


class ArithmeticReadout:
    """Each operator has separate weights for the two signed operand channels."""

    def __init__(self):
        self.weights: dict[str, list[float]] = {}

    def _activity(self, left: int, right: int) -> tuple[int, int, int, int]:
        # Positive and negative values use separate populations. One count
        # represents one input spike during the operand's encoding window.
        return max(left, 0), max(-left, 0), max(right, 0), max(-right, 0)

    def learn(self, operation: str, left: int, right: int, target: int) -> None:
        activity = self._activity(left, right)
        weights = self.weights.setdefault(operation, [0.0] * len(activity))
        prediction = sum(weight * count for weight, count in zip(weights, activity))
        scale = 0.5 * (target - prediction) / (1 + sum(count * count for count in activity))
        for index, count in enumerate(activity):
            weights[index] += scale * count

    def predict(self, operation: str, left: int, right: int) -> int:
        if operation not in self.weights:
            raise ValueError(f"no training examples for {operation}")
        activity = self._activity(left, right)
        return round(sum(weight * count for weight, count in zip(self.weights[operation], activity)))


class ProgramState:
    """Use learned arithmetic to predict a register value in a restricted grammar."""

    def __init__(self, arithmetic: ArithmeticReadout):
        self.arithmetic = arithmetic

    def predict(self, source: str, query: str) -> int:
        registers: dict[str, int] = {}
        for statement in ast.parse(source, mode="exec").body:
            if (
                not isinstance(statement, ast.Assign)
                or len(statement.targets) != 1
                or not isinstance(statement.targets[0], ast.Name)
            ):
                raise ValueError("expected an assignment to a single variable")
            value = self._value(statement.value, registers)
            registers[statement.targets[0].id] = value
        if query not in registers:
            raise ValueError(f"variable {query!r} is unassigned")
        return registers[query]

    def _value(self, expression: ast.expr, registers: dict[str, int]) -> int:
        if isinstance(expression, ast.Name):
            if expression.id not in registers:
                raise ValueError(f"variable {expression.id!r} is unassigned")
            return registers[expression.id]
        if isinstance(expression, ast.UnaryOp) and isinstance(expression.op, (ast.USub, ast.UAdd)):
            operand = expression.operand
            if isinstance(operand, ast.Constant) and type(operand.value) is int:
                value = self._value(operand, registers)
                return -value if isinstance(expression.op, ast.USub) else value
        if isinstance(expression, ast.Constant) and type(expression.value) is int:
            if abs(expression.value) <= MAX_LITERAL:
                return expression.value
            raise ValueError(f"integer literals must be within ±{MAX_LITERAL}")
        if isinstance(expression, ast.BinOp) and type(expression.op) in OPERATORS:
            left = self._value(expression.left, registers)
            right = self._value(expression.right, registers)
            return self.arithmetic.predict(OPERATORS[type(expression.op)], left, right)
        raise ValueError("expected an integer, variable, addition, or subtraction")
