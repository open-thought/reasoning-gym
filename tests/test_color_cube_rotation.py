import re

import pytest

from reasoning_gym import create_dataset
from reasoning_gym.cognition.color_cube_rotation import (
    Color,
    ColorCubeRotationConfig,
    ColorCubeRotationCurriculum,
    ColorCubeRotationDataset,
    Cube,
    Side,
)


def test_color_cube_rotation_generation():
    dataset = create_dataset("color_cube_rotation", seed=42, size=10)
    assert isinstance(dataset, ColorCubeRotationDataset)

    for item in dataset:
        # Check required keys exist
        assert "question" in item
        assert "answer" in item
        assert "metadata" in item

        # Validate story format
        question = item["question"]
        assert "A cube has:" in question
        assert "side" in question
        assert any(word in question for word in ["rotated", "turned"])
        assert "What is now the color" in question

        # Validate answer is a valid color
        assert item["answer"] in [c.value for c in Color]

        # Validate metadata
        assert "initial_state" in item["metadata"]
        assert "rotations" in item["metadata"]
        assert "target_side" in item["metadata"]
        assert "num_rotations" in item["metadata"]
        assert item["metadata"]["num_rotations"] >= 1


def test_color_cube_rotation_config():
    # Test invalid config raises assertion
    with pytest.raises(AssertionError):
        dataset = create_dataset("color_cube_rotation", min_rotations=0)

    with pytest.raises(AssertionError):
        dataset = create_dataset("color_cube_rotation", max_rotations=1, min_rotations=2)


def test_deterministic_generation():
    dataset1 = create_dataset("color_cube_rotation", seed=42, size=5)
    dataset2 = create_dataset("color_cube_rotation", seed=42, size=5)

    for i in range(5):
        assert dataset1[i]["question"] == dataset2[i]["question"]
        assert dataset1[i]["answer"] == dataset2[i]["answer"]

    for item in dataset1:
        assert isinstance(item, dict)
        assert "question" in item
        assert "answer" in item
        assert "metadata" in item

        # Test the scoring
        assert dataset1.score_answer(answer=item["answer"], entry=item) == 1.0
        assert dataset1.score_answer(answer=None, entry=item) == 0.0


def test_cube_rotations():
    # Test individual rotation operations
    cube = Cube(
        {
            Side.TOP: Color.RED,
            Side.RIGHT: Color.GREEN,
            Side.FRONT: Color.BLUE,
            Side.LEFT: Color.YELLOW,
            Side.BACK: Color.WHITE,
            Side.BOTTOM: Color.ORANGE,
        }
    )

    # Test front to top rotation
    original = cube.colors.copy()
    cube.rotate_front_to_top()
    assert cube.colors[Side.TOP] == original[Side.FRONT]
    assert cube.colors[Side.FRONT] == original[Side.BOTTOM]
    assert cube.colors[Side.BOTTOM] == original[Side.BACK]
    assert cube.colors[Side.BACK] == original[Side.TOP]
    assert cube.colors[Side.RIGHT] == original[Side.RIGHT]  # Unchanged
    assert cube.colors[Side.LEFT] == original[Side.LEFT]  # Unchanged


def test_question_has_a_single_answer():
    """Replay the rotations using only the question text. Every reading of it must give the stored answer."""

    def turn(colors, to_top):
        # Quarter turn that brings `to_top` to the top: each side takes the color of the next one in the ring.
        opposite = {"front": "back", "back": "front", "left": "right", "right": "left"}
        ring = ["top", to_top, "bottom", opposite[to_top]]
        return {**colors, **{side: colors[ring[(i + 1) % 4]] for i, side in enumerate(ring)}}

    dataset = create_dataset("color_cube_rotation", seed=42, size=200, min_rotations=1, max_rotations=5)
    bottom_turns = 0
    for item in dataset:
        initial, *steps, final = item["question"].split("\n\n")
        cubes = [{side: color for color, side in re.findall(r"- a (\w+) (\w+) side", initial)}]
        for step in steps:
            to_top = re.search(r"\b(front|back|left|right|bottom)\b", step).group(1)
            if to_top != "bottom":
                cubes = [turn(cube, to_top) for cube in cubes]
                continue
            bottom_turns += 1
            # A half turn can go over the front or over the right side, unless the question says which.
            ways = ["front"] if "leaves the left and right sides where they are" in step else ["front", "right"]
            cubes = [turn(turn(cube, way), way) for cube in cubes for way in ways]

        target = re.search(r"color of the (\w+) side", final).group(1)
        assert {cube[target] for cube in cubes} == {item["answer"]}, item["question"]

    assert bottom_turns > 0


def test_color_cube_curriculum():
    curriculum = ColorCubeRotationCurriculum()

    base_value = {"size": 150, "seed": 1}

    base_cfg: ColorCubeRotationConfig = curriculum.generate_configuration(base_value)
    assert base_cfg.seed == 1
    assert base_cfg.size == 150
    assert base_cfg.min_rotations == 1 and base_cfg.max_rotations == 5

    # test incrementing attribute levels
    curriculum.increment_attr_level("rotations")
    increased_cfg = curriculum.generate_configuration(base_value)
    assert increased_cfg.min_rotations == 1 and increased_cfg.max_rotations == 10

    # test decrementing attribute level
    curriculum.decrement_attr_level("rotations")
    partially_decreased_cfg = curriculum.generate_configuration(base_value)
    assert partially_decreased_cfg.min_rotations == 1 and partially_decreased_cfg.max_rotations == 5
