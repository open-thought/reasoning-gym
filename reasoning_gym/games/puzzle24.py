import re
from dataclasses import dataclass
from fractions import Fraction
from random import Random
from typing import TYPE_CHECKING, Any, Optional

from ..coaching import BaseCurriculum, RangeAttributeDefinition
from ..factory import ProceduralDataset, register_dataset

if TYPE_CHECKING:
    import sympy
    from sympy import Symbol

QUESTION_TEMPLATE = """Make 24 using {numbers}. You can only use each number once. You can use the operators {operators}.
Final answer format instructions:
1. Provide your final answer as a arithmetic expression (no '=' sign).
2. Do not include the target number in the expression.
3. Use '*' for multiplication.
4. Use '/' for division.
"""

DATASET_NAME = "puzzle24"

_ALLOWED_ANSWER_RE = re.compile(r"[\d\s()+\-*/]+")
_NUMBER_RE = re.compile(r"\d+")
_CACHED_SYMBOLS: list["Symbol"] = []


def _get_symbols(num_terms: int) -> list["Symbol"]:
    global _CACHED_SYMBOLS
    if num_terms > len(_CACHED_SYMBOLS):
        from sympy import symbols

        _CACHED_SYMBOLS = list(symbols(f"x:{num_terms}"))
    return _CACHED_SYMBOLS[:num_terms]


def _format_expression(ops: list[str], numbers: list[int], syms: list["Symbol"]) -> str:
    expr = syms[0]
    for i in range(1, len(numbers)):
        op = ops[i - 1]
        sym = syms[i]
        if op == "+":
            expr = expr + sym
        elif op == "-":
            expr = expr - sym
        elif op == "*":
            expr = expr * sym
        else:
            expr = expr / sym
    expr_str = str(expr)
    for sym, num in zip(syms, numbers):
        expr_str = expr_str.replace(str(sym), str(num))
    return expr_str


def _eval_plain_arithmetic(expr: str) -> int | Fraction:
    """Exact recursive-descent evaluator for plain arithmetic expressions.

    Uses Python ``int`` on the fast path and promotes to exact ``Fraction`` on
    non-exact division, matching Python/SymPy operator precedence while
    rejecting malformed syntax, leading zeros, internal newlines, and adjacent
    primary expressions.
    """
    stripped = expr.strip("\n")
    if "\n" in stripped or "\r" in stripped:
        raise SyntaxError("multiline expression is not supported")
    n = len(stripped)
    if n == 0 or not stripped.strip():
        raise SyntaxError("empty expression")

    pos = 0
    is_int = True

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and stripped[pos].isspace():
            pos += 1

    def reject_adjacent_primary() -> None:
        if pos < n:
            p = pos
            while p < n and stripped[p].isspace():
                p += 1
            if p < n and ("0" <= stripped[p] <= "9" or stripped[p] == "("):
                raise SyntaxError("adjacent primary expression")

    def parse_sum() -> int | Fraction:
        nonlocal pos, is_int
        val = parse_product()
        while True:
            skip_ws()
            if pos < n and (ch := stripped[pos]) in "+-":
                pos += 1
                rhs = parse_product()
                val = (val + rhs) if ch == "+" else (val - rhs)
                if not is_int and isinstance(val, Fraction) and val.denominator == 1:
                    val = val.numerator
                    is_int = True
            else:
                return val

    def parse_product() -> int | Fraction:
        nonlocal pos, is_int
        val = parse_unary()
        while True:
            skip_ws()
            if pos < n and (ch := stripped[pos]) in "*/":
                pos += 1
                rhs = parse_unary()
                if ch == "*":
                    val = val * rhs
                else:
                    if rhs == 0:
                        raise ZeroDivisionError("division by zero")
                    if is_int:
                        if val % rhs == 0:
                            val = val // rhs
                        else:
                            val = Fraction(val, rhs)
                            is_int = False
                    else:
                        val = val / rhs
                        if isinstance(val, Fraction) and val.denominator == 1:
                            val = val.numerator
                            is_int = True
            else:
                return val

    def parse_unary() -> int | Fraction:
        nonlocal pos
        skip_ws()
        if pos < n and stripped[pos] == "+":
            pos += 1
            return parse_unary()
        if pos < n and stripped[pos] == "-":
            pos += 1
            return -parse_unary()
        return parse_primary()

    def parse_primary() -> int | Fraction:
        nonlocal pos
        skip_ws()
        if pos >= n:
            raise SyntaxError("unexpected end of expression")
        ch = stripped[pos]
        if ch == "(":
            pos += 1
            val = parse_sum()
            skip_ws()
            if pos >= n or stripped[pos] != ")":
                raise SyntaxError("unmatched '('")
            pos += 1
            reject_adjacent_primary()
            return val
        if "0" <= ch <= "9":
            start = pos
            has_nonzero = False
            while pos < n and "0" <= stripped[pos] <= "9":
                if stripped[pos] != "0":
                    has_nonzero = True
                pos += 1
            if has_nonzero and stripped[start] == "0":
                raise SyntaxError("leading zeros in decimal integer literal")
            reject_adjacent_primary()
            return int(stripped[start:pos])
        raise SyntaxError(f"unexpected character {ch!r}")

    result = parse_sum()
    skip_ws()
    if pos != n:
        raise SyntaxError("unexpected trailing characters")
    return result


@dataclass
class Puzzle24Config:
    operators: tuple = ("+", "-", "*", "/")
    min_value: int = 1
    max_value: int = 10
    seed: Optional[int] = None
    size: int = 500

    def validate(self):
        assert len(self.operators) > 0, "At least one operator is required"
        assert self.min_value <= self.max_value, "Minimum value must be less than or equal to maximum value"
        assert self.min_value >= 1, "Minimum value must be at least 1"
        assert self.max_value <= 10, "Maximum value must be at most 10"
        assert self.size > 0, "Size must be greater than 0"


class Puzzle24Dataset(ProceduralDataset):
    def __init__(self, config: Puzzle24Config):
        super().__init__(config=config, seed=config.seed, size=config.size)

    def _generate_candidate_fast(self, rng: Random, num_terms: int) -> tuple[int | Fraction, list[int], list[str]]:
        """Evaluate a random candidate expression numerically without constructing SymPy ASTs."""
        min_value = self.config.min_value
        max_value = self.config.max_value
        operators = self.config.operators
        allow_minus = "-" in operators
        allow_plus = "+" in operators

        numbers = [rng.randint(min_value, max_value) for _ in range(num_terms)]
        val: int | Fraction = numbers[0]
        ops: list[str] = []

        for i in range(1, num_terms):
            op = rng.choice(operators)
            if op == "+":
                val = val + numbers[i]
                ops.append("+")
            elif op == "-":
                val = val - numbers[i]
                ops.append("-")
            elif op == "*":
                val = val * numbers[i]
                ops.append("*")
            else:
                ni = numbers[i]
                if ni != 0:
                    remaining = [n for n in numbers[i:] if n != 0]
                    rng.shuffle(remaining)
                    found_divisor = False
                    for div in remaining:
                        if val % div == 0:
                            numbers[i] = div
                            val = (val // div) if isinstance(val, int) else int(val / div)
                            ops.append("/")
                            found_divisor = True
                            break
                    if not found_divisor:
                        # Fall back to an operator the config allows, so the answer passes score_answer.
                        if allow_minus or not allow_plus:
                            val = val - ni
                            ops.append("-")
                        else:
                            val = val + ni
                            ops.append("+")
                else:
                    val = val + ni
                    ops.append("+")

        return val, numbers, ops

    def _generate_candidate_expression(
        self, rng: Random, num_terms: int
    ) -> tuple["sympy.Expr", list[int], list["Symbol"]]:
        """Generate a candidate expression with random numbers and operators

        Args:
            rng: Random number generator
            num_terms: Number of terms to include

        Returns:
            Tuple of (sympy expression, list of numbers, list of symbols)
        """
        # Generate random numbers
        numbers = [rng.randint(self.config.min_value, self.config.max_value) for _ in range(num_terms)]

        # Create symbols for building expression
        syms = _get_symbols(num_terms)

        # Build random expression
        expr = syms[0]

        for i in range(1, num_terms):
            op = rng.choice(self.config.operators)
            if op == "+":
                expr = expr + syms[i]
            elif op == "-":
                expr = expr - syms[i]
            elif op == "*":
                expr = expr * syms[i]
            else:
                if numbers[i] != 0:
                    current = int(expr.subs({sym: num for sym, num in zip(syms[:i], numbers[:i])}))
                    remaining = [n for n in numbers[i:] if n != 0]
                    rng.shuffle(remaining)
                    found_divisor = False
                    for div in remaining:
                        if current % div == 0:
                            numbers[i] = div
                            expr = expr / syms[i]
                            found_divisor = True
                            break
                    if not found_divisor:
                        # Fall back to an operator the config allows, so the answer passes score_answer.
                        if "-" in self.config.operators or "+" not in self.config.operators:
                            expr = expr - syms[i]
                        else:
                            expr = expr + syms[i]
                else:
                    expr = expr + syms[i]

        return expr, numbers, syms

    def __getitem__(self, idx: int) -> dict:
        rng = Random(self.seed + idx)
        while True:
            val, numbers, ops = self._generate_candidate_fast(rng, 4)
            if val == 24:
                break
        expr_str = _format_expression(ops, numbers, _get_symbols(4))

        question = QUESTION_TEMPLATE.format(
            numbers=", ".join(map(str, numbers)), operators=", ".join(self.config.operators)
        )
        return {
            "question": question,
            "answer": expr_str,
            "metadata": {
                "source_dataset": DATASET_NAME,
                "source_index": idx,
                "numbers": numbers,
                "difficulty": {"value": (self.config.min_value, self.config.max_value)},
            },
        }

    def score_answer(self, answer: Optional[str], entry: dict[str, Any]) -> float:
        reward = 0.01
        if answer is not None:
            try:
                answer = answer.strip()
                # Only plain arithmetic is accepted; reject split power/floor-division operators too.
                if not _ALLOWED_ANSWER_RE.fullmatch(answer):
                    return reward
                compact = "".join(answer.split())
                if "**" in compact or "//" in compact:
                    return reward
                if any(op in answer and op not in self.config.operators for op in "+-*/"):
                    return reward
                used_numbers = sorted(int(num) for num in _NUMBER_RE.findall(answer))
                if used_numbers != sorted(entry["metadata"]["numbers"]):
                    return reward
                if _eval_plain_arithmetic(answer) == 24:
                    reward = 1.0
            except Exception:
                reward = 0.01
        return reward


class Puzzle24Curriculum(BaseCurriculum):
    def __init__(self):
        super().__init__(Puzzle24Curriculum.__name__, Puzzle24Config)

        # Define attributes
        self._define_attributes(
            RangeAttributeDefinition(
                name="value",
                levels=[1, 5, 6, 7, 8, 9, 10],
                description="Value of the numbers used in the expression",
                lower_field_name="min_value",
                upper_field_name="max_value",
                ensure_interval=True,
            ),
        )


register_dataset(DATASET_NAME, Puzzle24Dataset, Puzzle24Config, Puzzle24Curriculum)
