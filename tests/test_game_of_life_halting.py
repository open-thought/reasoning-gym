import pytest

from reasoning_gym.algorithmic.game_of_life_halting import (
    GameOfLifeHaltingConfig,
    GameOfLifeHaltingCurriculum,
    GameOfLifeHaltingDataset,
)


def test_game_of_life():
    """Test basic properties and solution of generated items"""

    # Easy
    config = GameOfLifeHaltingConfig(
        seed=42, size=10, difficulty=3, grid_size_x=25, grid_size_y=25, max_simulation_steps=99
    )
    dataset = GameOfLifeHaltingDataset(config)

    for item in dataset:
        assert isinstance(item, dict)
        assert "question" in item
        assert "answer" in item
        assert "metadata" in item

        # Check metadata contains required fields
        assert "grid_size_x" in item["metadata"]
        assert "grid_size_y" in item["metadata"]

        # Test the scoring
        correct_answer = item["answer"]
        wrong_answer = "False" if correct_answer == "True" else "True"

        assert dataset.score_answer(answer=correct_answer, entry=item) == 1.0
        assert dataset.score_answer(answer=f"  {correct_answer.lower()}  ", entry=item) == 1.0
        assert dataset.score_answer(answer=wrong_answer, entry=item) == 0.0
        assert dataset.score_answer(answer="banana", entry=item) == 0.0
        assert dataset.score_answer(answer="", entry=item) == 0.0
        assert dataset.score_answer(answer=None, entry=item) == 0.0


def test_game_of_life_halting_large_board_is_complete():
    config = GameOfLifeHaltingConfig(
        seed=45, size=2, grid_size_x=50, grid_size_y=50, difficulty=2, num_oscillators=7, max_simulation_steps=50
    )
    dataset = GameOfLifeHaltingDataset(config)
    first, second = dataset[0], dataset[1]

    for item in (first, second):
        board = item["question"].split("Initial board:\n")[1]
        rows = [line.strip(" []").split() for line in board.splitlines()]
        assert len(rows) == config.grid_size_x
        assert all(len(row) == config.grid_size_y for row in rows)
        assert all(cell in ("0", "1") for row in rows for cell in row)

    assert first["answer"] != second["answer"]
    assert first["question"] != second["question"]


def test_game_of_life_halting_deterministic():
    """Test that dataset generates same items with same seed"""
    config = GameOfLifeHaltingConfig(seed=42, size=10)
    config2 = GameOfLifeHaltingConfig(seed=43, size=10)
    dataset1 = GameOfLifeHaltingDataset(config)
    dataset2 = GameOfLifeHaltingDataset(config)
    dataset3 = GameOfLifeHaltingDataset(config2)

    for i in range(len(dataset1)):
        assert dataset1[i] == dataset2[i]
        assert dataset1[i] != dataset3[i]


def test_game_of_life_halting_curriculum():
    """Test the curriculum for complex arithmetic."""
    curriculum = GameOfLifeHaltingCurriculum()
    base_value = {"size": 150, "seed": 1}

    base_cfg: GameOfLifeHaltingCurriculum = curriculum.generate_configuration(base_value)

    assert base_cfg.seed == 1
    assert base_cfg.size == 150
    assert base_cfg.grid_size_x == 10
    assert base_cfg.grid_size_y == 10
    assert base_cfg.difficulty == 1
    assert base_cfg.num_oscillators == 3
    assert base_cfg.max_simulation_steps == 20

    # Test and validate increase in levels
    curriculum.increment_attr_level("grid_size_x")
    curriculum.increment_attr_level("grid_size_y")
    curriculum.increment_attr_level("difficulty")
    curriculum.increment_attr_level("num_oscillators")
    curriculum.increment_attr_level("max_simulation_steps")

    increased_cfg: GameOfLifeHaltingCurriculum = curriculum.generate_configuration(base_value)
    assert increased_cfg.grid_size_x == 25
    assert increased_cfg.grid_size_y == 25
    assert increased_cfg.difficulty == 2
    assert increased_cfg.num_oscillators == 7
    assert increased_cfg.max_simulation_steps == 50
