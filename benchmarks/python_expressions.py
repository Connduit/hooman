"""Score arithmetic expressions without executing submitted Python code."""

import ast
import operator
from collections.abc import Callable

from benchmarks.python_tasks import Example

BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
}
COMPARISONS = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
}
FUNCTIONS = {"abs": abs, "min": min, "max": max}


def compile_expression(
    source: str, allowed: set[str] | None,
) -> Callable[[int, int], int]:
    if len(source) > 256:
        raise ValueError("expression is too long")
    try:
        tree = ast.parse(source.strip(), mode="eval").body
    except SyntaxError as error:
        raise ValueError("expected a Python expression") from error
    if allowed is not None and ast.dump(tree) not in allowed:
        raise ValueError("expression is outside the shared grammar")

    def build(node: ast.expr) -> Callable[[dict[str, int]], int]:
        if isinstance(node, ast.Name) and node.id in ("a", "b"):
            return lambda env: env[node.id]
        if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 1000:
            return lambda env: node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            operand = build(node.operand)
            sign = -1 if isinstance(node.op, ast.USub) else 1
            return lambda env: sign * operand(env)
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            left, right = build(node.left), build(node.right)
            operation = BINARY[type(node.op)]
            return lambda env: operation(left(env), right(env))
        if isinstance(node, ast.IfExp) and isinstance(node.test, ast.Compare):
            test = node.test
            if len(test.ops) == 1 and type(test.ops[0]) in COMPARISONS:
                left, right = build(test.left), build(test.comparators[0])
                compare = COMPARISONS[type(test.ops[0])]
                yes, no = build(node.body), build(node.orelse)
                return lambda env: yes(env) if compare(left(env), right(env)) else no(env)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in FUNCTIONS and len(node.args) == (1 if name == "abs" else 2):
                function = FUNCTIONS[name]
                args = tuple(build(argument) for argument in node.args)
                return lambda env: function(*(argument(env) for argument in args))
        raise ValueError("unsupported expression construct")

    evaluate = build(tree)
    return lambda a, b: evaluate({"a": a, "b": b})


def passes(expression: Callable[[int, int], int], examples: tuple[Example, ...]) -> bool:
    try:
        return all(expression(a, b) == expected for a, b, expected in examples)
    except ArithmeticError:
        return False
