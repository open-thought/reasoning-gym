from fractions import Fraction
from math import floor
from random import Random

import pytest

from reasoning_gym.arithmetic.gsm_symbolic import GSMSymbolicDataset, GSMSymbolicDatasetConfig


def test_gsm_symbolic_config_validation():
    """Test that config validation works"""
    config = GSMSymbolicDatasetConfig(size=-1)
    with pytest.raises(AssertionError):
        config.validate()


def test_gsm_symbolic_deterministic():
    """Test that dataset generates same items with same seed"""
    config = GSMSymbolicDatasetConfig(seed=42, size=10)
    dataset1 = GSMSymbolicDataset(config)
    dataset2 = GSMSymbolicDataset(config)

    for i in range(len(dataset1)):
        assert dataset1[i] == dataset2[i]


def test_gsm_symbolic_items():
    """Test basic properties of generated items"""
    config = GSMSymbolicDatasetConfig(size=100, seed=42)
    dataset = GSMSymbolicDataset(config)

    for i in range(len(dataset)):
        item = dataset[i]
        assert isinstance(item, dict)
        assert "question" in item
        assert "answer" in item
        assert isinstance(item["question"], str)
        assert isinstance(item["answer"], str)


def test_gsm_symbolic_iteration():
    """Test that iteration respects dataset size"""
    config = GSMSymbolicDatasetConfig(size=5, seed=42)  # Small size for testing
    dataset = GSMSymbolicDataset(config)

    # Test manual iteration
    items = []
    for item in dataset:
        items.append(item)
    assert len(items) == config.size, "Iterator should yield exactly size items"

    # Test list conversion
    items = list(dataset)
    assert len(items) == config.size, "Iterator should yield exactly size items"

    # Test multiple iterations
    first_items = list(dataset)
    second_items = list(dataset)
    assert first_items == second_items, "Multiple iterations should yield same items"


def test_gsm_symbolic_generators():
    """Test generator loading and access"""
    config = GSMSymbolicDatasetConfig()
    dataset = GSMSymbolicDataset(config)

    # Test lazy loading
    assert dataset._generators is None
    _ = dataset.generators  # Access to trigger loading
    assert dataset._generators is not None

    # Test generator mapping
    assert isinstance(dataset.generators, dict)
    assert len(dataset.generators) > 0
    i = 0
    rng = Random(18)
    for key in sorted(dataset.generators.keys()):
        generator = dataset.generators[key]
        assert callable(generator)

        print(i, key)
        answer_set = set()
        question_set = set()
        for j in range(10):
            x = generator(rng, difficulty=1.0)
            question_set.add(x["question"])
            answer_set.add(x["answer"])
            # if j == 123:
            #     print(f"[{j}] q: {x['question']}")
            #     print(f"a: {x['answer']}")
            #     print()
        print(f"ok: q={len(question_set)}, a={len(answer_set)}")

        i += 1


def test_gsm_symbolic_score_answer():
    """Test score answer function"""
    config = GSMSymbolicDatasetConfig(size=100, seed=42)
    dataset = GSMSymbolicDataset(config)

    for i in range(len(dataset)):
        item = dataset[i]
        score = dataset.score_answer(item["answer"], item)
        assert score == 1.0


@pytest.mark.parametrize(
    "answer, expected, score",
    [
        ("-1", "-1", 1.0),
        ("The answer is -2.5.", "-2.5", 1.0),
        ("1", "-1", 0.01),
        ("-1", "1", 0.01),
        ("10-7", "10", 1.0),  # a minus after a number is not a sign
    ],
)
def test_gsm_symbolic_score_answer_sign(answer, expected, score):
    """The sign of an answer is part of its value"""
    dataset = GSMSymbolicDataset(GSMSymbolicDatasetConfig(size=1, seed=42))
    assert dataset.score_answer(answer, {"answer": expected}) == score


def test_gsm_symbolic_comet_ages():
    """The comet question never asks for an age before birth, or gives an age of 100 or more"""
    generator = GSMSymbolicDataset(GSMSymbolicDatasetConfig(size=1, seed=42)).generators[24]
    rng = Random(42)
    for _ in range(1000):
        variables = generator(rng, 1.0)["metadata"]["variables"]
        assert variables["first_viewing_age"] > 0
        assert variables["second_viewing_age"] < 100


def exact_students_leaving(v):
    group1 = Fraction(v["total_students"] * v["percent_group1"], 100)
    return group1 + (v["total_students"] - group1) * v["percent_group23"] / 100


def exact_rounded_prices(v):
    # half a dollar rounds up, as the explanation in the answer says
    prices = [floor(Fraction(str(price)) + Fraction(1, 2)) for price in v["original_prices"]]
    return sum(price * quantity for price, quantity in zip(prices, v["quantities"]))


@pytest.mark.parametrize(
    "task, exact_answer",
    [
        (2, exact_students_leaving),
        (3, lambda v: Fraction(v["total_minutes"], 60)),
        (4, lambda v: Fraction(v["num_jars"] * v["per_jar"], v["per_pan"])),
        (40, lambda v: 4 * v["n1"] + Fraction(2 * v["n1"] * v["p"], 100)),
        (
            49,
            lambda v: Fraction(
                v["total_spent"] * (100 - v["percent_change"]) - v["num_item1"] * v["price1"], v["price2"]
            ),
        ),
        (
            60,
            lambda v: v["beach_time"]
            + Fraction(v["sidewalk_distance"] * v["beach_time"], v["speed_multiplier"] * v["beach_distance"]),
        ),
        (75, lambda v: Fraction(v["n1"], 2) + 3 * v["n2"]),
        (92, exact_rounded_prices),
        (
            99,
            lambda v: Fraction(f"{v['initial_amount']:.2f}") - v["quantity"] * Fraction(str(v["unit_price"])),
        ),
    ],
)
def test_gsm_symbolic_exact_answers(task, exact_answer):
    """The answer is the exact result for the numbers in the question, not a truncated one"""
    generator = GSMSymbolicDataset(GSMSymbolicDatasetConfig(size=1, seed=42)).generators[task]
    rng = Random(42)
    for _ in range(3000):
        item = generator(rng, 1.0)
        assert Fraction(item["answer"]) == exact_answer(item["metadata"]["variables"]), item["question"]
