import re
from dataclasses import dataclass
from fractions import Fraction
from random import Random
from typing import TYPE_CHECKING, Any, Optional

from ..coaching import BaseCurriculum, RangeAttributeDefinition
from ..factory import ProceduralDataset, register_dataset
from .puzzle24 import _eval_plain_arithmetic

if TYPE_CHECKING:
    import sympy
    from sympy import Symbol

QUESTION_FORMAT_TEMPLATE = """{question}

Final answer format instructions:
1. Provide your solution as a arithmetic expression (no '=' sign).
2. Do not include the target number in the expression.
3. Use '*' for multiplication.
4. Use '/' for division.
5. Do not include any other text or formatting.
"""


DATASET_NAME = "countdown"

_num_re = re.compile(r"\b\d+\b")  # pre-compile once, reuse
_plain_arith_re = re.compile(r"[0-9+\-*/()]+")
_CACHED_SYMBOLS: list["Symbol"] = []


def _get_symbols(num_terms: int) -> list["Symbol"]:
    global _CACHED_SYMBOLS
    if num_terms > len(_CACHED_SYMBOLS):
        from sympy import symbols

        _CACHED_SYMBOLS = list(symbols(f"x_0:{num_terms}"))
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
    replacements = [(str(sym), str(num)) for sym, num in zip(syms, numbers)]
    replacements.sort(key=lambda x: len(x[0]), reverse=True)
    for sym_name, num_str in replacements:
        expr_str = expr_str.replace(sym_name, num_str)
    for sym, num in zip(syms, numbers):
        expr_str = expr_str.replace(str(sym), str(num))
    return expr_str


def _extract_ints(expr_str: str) -> list[int]:
    """
    Fast path: grab the literal integers that appear in the source text.
    Handles duplicates correctly (e.g. “1 + 1 + 81” ⇒ [1, 1, 81]).
    """
    return [int(m) for m in _num_re.findall(expr_str)]


def _is_plain_arithmetic(expr_str: str) -> bool:
    """
    True if the text holds only whole numbers, brackets and the operators + - * /.
    Rejects floats/hex/scientific notation, "//" and "**" extra operators, and nested powers.
    """
    compact = "".join(expr_str.split())
    return _plain_arith_re.fullmatch(compact) is not None and "**" not in compact and "//" not in compact


@dataclass
class CountdownConfig:
    """Configuration for Countdown Number Game task generation"""

    min_numbers: int = 4  # Minimum numbers to provide
    max_numbers: int = 6  # Maximum numbers to provide
    min_value: int = 1  # Minimum value for source numbers
    max_value: int = 100  # Maximum value for source numbers
    min_target: int = 100  # Minimum target value
    max_target: int = 999  # Maximum target value
    operators: tuple = ("+", "-", "*", "/")  # Allowed operators
    shuffle: bool = True  # Whether to shuffle the order of source numbers
    seed: Optional[int] = None
    size: int = 500

    def validate(self) -> None:
        """Validate configuration parameters"""
        assert self.min_numbers > 1, "min_numbers must be greater than 1"
        assert self.max_numbers >= self.min_numbers, "max_numbers must be >= min_numbers"
        assert self.min_value > 0, "min_value must be positive"
        assert self.max_value >= self.min_value, "max_value must be >= min_value"
        assert self.min_target > 0, "min_target must be positive"
        assert self.max_target >= self.min_target, "max_target must be >= min_target"
        assert len(self.operators) > 0, "must specify at least one operator"
        assert all(op in ("+", "-", "*", "/") for op in self.operators), "invalid operator specified"


class CountdownDataset(ProceduralDataset):
    """Generates Countdown Number Game tasks"""

    def __init__(self, config: CountdownConfig):
        self._prompt_templates = [
            "Using all the numbers {numbers}, create an expression that equals {target}.\nYou can only use each number once.",
            "Find a way to make {target} using all of these numbers: {numbers}.\nEach number can only be used once.",
            "Calculate {target} using all of these numbers: {numbers}.\nEach number may be used at most once.",
        ]
        super().__init__(config=config, seed=config.seed, size=config.size)

    def __getitem__(self, idx: int) -> dict:
        """Generate a single Countdown Game task

        Returns:
            dict with keys:
                - question: str, the task description with numbers and target
                - answer: str, one possible solution expression
                - metadata: dict with generation parameters
        """
        rng = Random(self.seed + idx)

        # Generate a valid expression and its result
        expression, numbers, target = self._generate_expression(rng)

        # Optionally randomize the order of numbers
        if self.config.shuffle:
            rng.shuffle(numbers)

        numbers_str = ", ".join(map(str, numbers))

        question = rng.choice(self._prompt_templates)
        question = question.format(numbers=numbers_str, target=target)

        return {
            "question": QUESTION_FORMAT_TEMPLATE.format(question=question),
            "answer": expression,
            "metadata": {
                "source_dataset": DATASET_NAME,
                "source_index": idx,
                "numbers": numbers,
                "target": target,
                "expression": expression,
                "difficulty": {
                    "numbers": (self.config.min_numbers, self.config.max_numbers),
                    "target": (self.config.min_target, self.config.max_target),
                    "value": (self.config.min_value, self.config.max_value),
                },
            },
        }

    def _generate_candidate_fast(self, rng: Random, num_terms: int) -> tuple[int | Fraction, list[int], list[str]]:
        """Evaluate a random candidate expression numerically without constructing SymPy ASTs."""
        min_value = self.config.min_value
        max_value = self.config.max_value
        operators = self.config.operators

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
            else:  # division
                ni = numbers[i]
                if ni != 0:  # Avoid division by zero
                    remaining = [n for n in numbers[i:] if n != 0]
                    rng.shuffle(remaining)  # Randomize order for variety
                    found_divisor = False
                    for div in remaining:
                        if val % div == 0:  # Check if divides evenly
                            numbers[i] = div
                            val = (val // div) if isinstance(val, int) else int(val / div)
                            ops.append("/")
                            found_divisor = True
                            break
                    if not found_divisor:
                        # If no number divides evenly, fallback to subtraction
                        val = val - ni
                        ops.append("-")
                else:
                    # Fallback to addition for zero
                    val = val + ni
                    ops.append("+")

        return val, numbers, ops

    def _generate_candidate_expression(
        self, rng: Random, num_terms: int
    ) -> tuple["sympy.Expr", list[int], list["Symbol"], str]:
        """Generate a candidate expression with random numbers and operators

        Args:
            rng: Random number generator
            num_terms: Number of terms to include

        Returns:
            Tuple of (sympy expression, list of numbers, list of symbols, expression string)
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
            else:  # division
                # Handle division carefully to ensure integer results
                if numbers[i] != 0:  # Avoid division by zero
                    # Get current value after substituting previous numbers
                    current = int(expr.subs({sym: num for sym, num in zip(syms[:i], numbers[:i])}))
                    # Try each remaining number to find one that divides evenly
                    remaining = [n for n in numbers[i:] if n != 0]
                    rng.shuffle(remaining)  # Randomize order for variety
                    found_divisor = False
                    for div in remaining:
                        if current % div == 0:  # Check if divides evenly
                            numbers[i] = div
                            expr = expr / syms[i]
                            found_divisor = True
                            break
                    if not found_divisor:
                        # If no number divides evenly, fallback to subtraction
                        expr = expr - syms[i]
                else:
                    # Fallback to addition for zero
                    expr = expr + syms[i]

        # Safely replace symbols with numbers (to avoid name conflicts)
        expr_str = str(expr)

        # Create a list of replacements: [(symbol_name, number_string), ...]
        replacements = []
        for i, sym in enumerate(syms):
            sym_name = str(sym)
            replacements.append((sym_name, str(numbers[i])))

        # Sort by symbol name length in descending order (replace longer names first)
        replacements.sort(key=lambda x: len(x[0]), reverse=True)

        # Perform the safe replacement
        for sym_name, num_str in replacements:
            expr_str = expr_str.replace(sym_name, num_str)

        return expr, numbers, syms, expr_str

    def _generate_expression(self, rng: Random) -> tuple[str, list[int], int]:
        """Generate a valid expression and its result

        Returns:
            Tuple of (expression string, list of numbers used, target value)
        """
        num_terms = rng.randint(self.config.min_numbers, self.config.max_numbers)
        min_target = self.config.min_target
        max_target = self.config.max_target

        max_attempts = 100
        for _ in range(max_attempts):
            try:
                target, numbers, ops = self._generate_candidate_fast(rng, num_terms)
                if min_target <= target <= max_target:
                    expr_str = _format_expression(ops, numbers, _get_symbols(num_terms))
                    return expr_str, numbers, target
            except (ValueError, ZeroDivisionError):
                continue

        raise ValueError(f"Failed to generate valid expression after {max_attempts} attempts")

    def score_answer(self, answer: Optional[str], entry: dict[str, Any]) -> float:
        """Determine if the solution provided solves the problem"""
        reward = 0.01  # Default reward

        if answer is None or not answer.strip():
            return reward

        if not _is_plain_arithmetic(answer):
            return reward

        try:
            used_numbers = _extract_ints(answer)
            target_numbers = entry["metadata"]["numbers"]

            if sorted(used_numbers) != sorted(target_numbers):
                return 0.05

            user_answer = _eval_plain_arithmetic(answer)
            target = entry["metadata"]["target"]
            if isinstance(user_answer, int):
                if user_answer == target:
                    return 1.0
            elif abs(user_answer - target) <= 1e-6:
                return 1.0

            return 0.05 if answer else 0.01
        except Exception:
            return 0.01


class CountdownCurriculum(BaseCurriculum):
    def __init__(self):
        super().__init__(CountdownCurriculum.__name__, CountdownConfig)

        # Define attributes
        self._define_attributes(
            RangeAttributeDefinition(
                name="numbers",
                levels=[3, 6, 9, 12, 15],
                description="Number of source numbers",
                lower_field_name="min_numbers",
                upper_field_name="max_numbers",
                ensure_interval=True,
            ),
            RangeAttributeDefinition(
                name="target",
                levels=[100, 500, 1000, 5000, 10000],
                description="Target number to reach",
                lower_field_name="min_target",
                upper_field_name="max_target",
                ensure_interval=True,
            ),
            RangeAttributeDefinition(
                name="value",
                levels=[1, 100, 200, 300],
                description="Value of numbers",
                lower_field_name="min_value",
                upper_field_name="max_value",
                ensure_interval=True,
            ),
        )


# Register the dataset
register_dataset(DATASET_NAME, CountdownDataset, CountdownConfig, CountdownCurriculum)
