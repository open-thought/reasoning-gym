import re
from decimal import ROUND_HALF_UP, Decimal, getcontext, localcontext
from fractions import Fraction

import pytest

from reasoning_gym.arithmetic.decimal_arithmetic import (
    DecimalArithmeticConfig,
    DecimalArithmeticCurriculum,
    DecimalArithmeticDataset,
)
from reasoning_gym.arithmetic.decimal_chain_sum import DecimalChainSumConfig, DecimalChainSumDataset


def test_decimal_arithmetic():
    """Test basic properties and solution of generated items"""

    # Easy
    config = DecimalArithmeticConfig(
        seed=42, size=2000, min_num_decimal_places=3, max_num_decimal_places=3, precision=5, min_terms=2, max_terms=3
    )
    dataset = DecimalArithmeticDataset(config)

    for item in dataset:
        assert isinstance(item, dict)
        assert "question" in item
        assert "answer" in item
        assert "metadata" in item

        # Test the scoring
        assert dataset.score_answer(answer=item["answer"], entry=item) == 1.0

    # M
    config = DecimalArithmeticConfig(
        seed=42, size=2000, min_num_decimal_places=3, max_num_decimal_places=6, precision=8, min_terms=3, max_terms=5
    )
    dataset = DecimalArithmeticDataset(config)

    for item in dataset:
        assert isinstance(item, dict)
        assert "question" in item
        assert "answer" in item
        assert "metadata" in item

        assert dataset.score_answer(answer=item["answer"], entry=item) == 1.0

    # H
    config = DecimalArithmeticConfig(
        seed=42, size=2000, min_num_decimal_places=3, max_num_decimal_places=13, precision=15, min_terms=3, max_terms=5
    )
    dataset = DecimalArithmeticDataset(config)

    for item in dataset:
        assert isinstance(item, dict)
        assert "question" in item
        assert "answer" in item
        assert "metadata" in item

        assert dataset.score_answer(answer=item["answer"], entry=item) == 1.0


def test_decimal_arithmetic_curriculum():
    """Test the decimal arithmetic curriculum generation and attribute adjustment"""
    curriculum = DecimalArithmeticCurriculum()

    base_value = {"size": 200, "seed": 42, "precision": 6}

    base_cfg: DecimalArithmeticConfig = curriculum.generate_configuration(base_value)
    assert base_cfg.seed == 42
    assert base_cfg.size == 200
    assert base_cfg.precision == 6
    assert base_cfg.min_num_decimal_places == 2 and base_cfg.max_num_decimal_places == 4

    # Test incrementing attribute level
    curriculum.increment_attr_level("decimal_places")
    increased_cfg = curriculum.generate_configuration(base_value)
    assert increased_cfg.min_num_decimal_places == 2 and increased_cfg.max_num_decimal_places == 6

    # Test incrementing attribute level again
    curriculum.increment_attr_level("decimal_places")
    further_increased_cfg = curriculum.generate_configuration(base_value)
    assert further_increased_cfg.min_num_decimal_places == 2 and further_increased_cfg.max_num_decimal_places == 8

    # Test decrementing attribute level
    curriculum.decrement_attr_level("decimal_places")
    decreased_cfg = curriculum.generate_configuration(base_value)
    assert decreased_cfg.min_num_decimal_places == 2 and decreased_cfg.max_num_decimal_places == 6

    # Test decrementing attribute level to base level
    curriculum.decrement_attr_level("decimal_places")
    base_level_cfg = curriculum.generate_configuration(base_value)
    assert base_level_cfg.min_num_decimal_places == 2 and base_level_cfg.max_num_decimal_places == 4


@pytest.mark.parametrize("precision, max_decimal_places", [(6, 4), (8, 6), (12, 3)])
def test_decimal_arithmetic_rounds_only_the_final_value(precision, max_decimal_places):
    """The answer is the exact result, rounded half up to the requested number of significant digits"""
    config = DecimalArithmeticConfig(
        seed=42,
        size=500,
        min_num_decimal_places=2,
        max_num_decimal_places=max_decimal_places,
        precision=precision,
        min_terms=2,
        max_terms=8,
    )
    for item in DecimalArithmeticDataset(config):
        expr = item["question"].splitlines()[-1].removesuffix(" = ?")
        exact = eval(re.sub(r"\d+\.\d+", r"Fraction('\g<0>')", expr), {"Fraction": Fraction})
        with localcontext() as ctx:
            ctx.prec = precision
            ctx.rounding = ROUND_HALF_UP
            expected = Decimal(exact.numerator) / Decimal(exact.denominator)
        assert Decimal(item["answer"]) == expected, expr


def test_decimal_context_is_restored():
    """Generating an item must not change the precision for other code in the thread"""
    with localcontext() as ctx:
        ctx.prec = 28
        chain_sum = DecimalChainSumDataset(DecimalChainSumConfig(seed=1, size=50))
        items_before = list(chain_sum)

        DecimalArithmeticDataset(DecimalArithmeticConfig(seed=0, size=1, precision=6))[0]

        assert getcontext().prec == 28
        assert list(chain_sum) == items_before
