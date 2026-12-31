import re
from datetime import date, datetime

import pytest

from reasoning_gym.arithmetic import TimeIntervalsConfig, TimeIntervalsCurriculum, TimeIntervalsDataset


def test_time_intervals_config_validation():
    """Test that invalid configs raise appropriate errors"""
    with pytest.raises(AssertionError):
        config = TimeIntervalsConfig(size=0)
        config.validate()

    with pytest.raises(AssertionError):
        config = TimeIntervalsConfig(max_time_difference_seconds=0)
        config.validate()

    with pytest.raises(AssertionError):
        config = TimeIntervalsConfig(max_date_difference_days=0)
        config.validate()

    with pytest.raises(AssertionError):
        config = TimeIntervalsConfig(min_date=date(2024, 1, 1), max_date=date(2023, 1, 1))
        config.validate()


def test_time_intervals_deterministic():
    """Test that dataset generates same items with same seed"""
    config = TimeIntervalsConfig(seed=42, size=10)
    dataset1 = TimeIntervalsDataset(config)
    dataset2 = TimeIntervalsDataset(config)

    for i in range(len(dataset1)):
        assert dataset1[i] == dataset2[i]


def test_time_intervals_items():
    """Test basic properties of generated items"""
    config = TimeIntervalsConfig(
        size=100,
        seed=42,
        max_time_difference_seconds=3600,  # 1 hour max
        max_date_difference_days=10,
    )
    dataset = TimeIntervalsDataset(config)

    for i in range(len(dataset)):
        item = dataset[i]
        assert isinstance(item, dict)
        assert "question" in item
        assert "answer" in item
        assert "metadata" in item
        assert "task_type" in item["metadata"]


def test_time_intervals_scoring():
    """Test the answer scoring functionality"""
    config = TimeIntervalsConfig(seed=42)
    dataset = TimeIntervalsDataset(config)

    # Generate a sample item
    item = dataset[0]

    # Test exact match
    assert dataset.score_answer(item["answer"], item) == 1.0

    # Test empty/None answers
    assert dataset.score_answer(None, item) == 0.0
    assert dataset.score_answer("", item) == 0.0

    # Test invalid format
    assert dataset.score_answer("invalid", item) == 0.0

    # Test close but not exact answers
    task_type = item["metadata"]["task_type"]
    if task_type == "date":
        expected = int(item["answer"])
        # Test answer off by 1 day
        score = dataset.score_answer(str(expected + 1), item)
        assert 0 < score < 1
    elif task_type.startswith("time"):
        # Test answer off by a few minutes
        if ":" in item["answer"]:
            parts = item["answer"].split(":")
            hours = int(parts[0])
            minutes = (int(parts[1]) + 5) % 60  # Add 5 minutes
            modified = f"{hours:02d}:{minutes:02d}"
            if len(parts) > 2:
                modified += ":" + parts[2]
            score = dataset.score_answer(modified, item)
            assert 0 < score < 1


def test_time_intervals_scoring_huge_number():
    """Test that a huge integer answer scores 0.0 instead of raising"""
    config = TimeIntervalsConfig(seed=42, size=50)
    dataset = TimeIntervalsDataset(config)

    # Each huge answer targets one branch: date, time*, datetime*
    task_types = [item["metadata"]["task_type"] for item in dataset]
    assert "date" in task_types
    assert any(task_type.startswith("time") for task_type in task_types)
    assert any(task_type.startswith("datetime") for task_type in task_types)

    for item in dataset:
        assert dataset.score_answer(item["answer"], item) == 1.0
        for answer in ["1" * 1000, "1" * 1000 + ":00", "1" * 400 + " days, 00:00"]:
            assert dataset.score_answer(answer, item) == 0.0


def test_weekday_datetime_format_keeps_time_and_offset():
    """Test that "(Weekday)" removal keeps the time and UTC offset that follow it"""
    fmt = "%Y-%m-%d (%A) %H:%M:%S %z"
    config = TimeIntervalsConfig(seed=42, size=300, task_types=["datetime_tz"])
    dataset = TimeIntervalsDataset(config)

    checked = 0
    for item in dataset:
        if item["metadata"]["format"] != fmt:
            continue
        start, end = re.findall(r"\d{4}-\d{2}-\d{2} \(\w+\) \d{2}:\d{2}:\d{2} [+-]\d{4}", item["question"])
        diff = datetime.strptime(end, fmt) - datetime.strptime(start, fmt)
        hours, rest = divmod(diff.seconds, 3600)
        minutes, seconds = divmod(rest, 60)
        expected = f"{diff.days} days, {hours:02d}:{minutes:02d}"
        if item["metadata"]["expected_format"] == "D days, HH:MM:SS":
            expected += f":{seconds:02d}"
        assert item["answer"] == expected
        checked += 1
    assert checked > 0


def test_oracle_answer():
    """Test that generated answer is marked correct"""
    config = TimeIntervalsConfig(seed=42, size=500)
    dataset = TimeIntervalsDataset(config)

    for i in range(len(dataset)):
        item = dataset[i]

        metadata = item["metadata"]
        assert "start_time" in metadata
        assert "end_time" in metadata

        assert dataset.score_answer(item["answer"], item) == 1.0


def test_time_intervals_curriculum():
    curriculum = TimeIntervalsCurriculum()

    base_value = {"size": 150, "seed": 1}

    base_cfg: TimeIntervalsConfig = curriculum.generate_configuration(base_value)
    assert base_cfg.seed == 1
    assert base_cfg.size == 150
    assert base_cfg.max_time_difference_seconds == 60
    assert base_cfg.max_date_difference_days == 1

    # test incrementing attribute levels
    curriculum.increment_attr_level("max_time_difference_seconds")
    curriculum.increment_attr_level("max_date_difference_days")
    increased_cfg = curriculum.generate_configuration(base_value)
    assert increased_cfg.max_time_difference_seconds == 60 * 60
    assert increased_cfg.max_date_difference_days == 7

    # test decrementing attribute level
    curriculum.decrement_attr_level("max_time_difference_seconds")
    partially_decreased_cfg = curriculum.generate_configuration(base_value)
    assert partially_decreased_cfg.max_time_difference_seconds == 60
    assert partially_decreased_cfg.max_date_difference_days == 7


def test_time_intervals_keep_milliseconds(monkeypatch):
    dataset = TimeIntervalsDataset(TimeIntervalsConfig(seed=42, size=1, task_types=["time_ms"]))
    times = ("10:00:00.000", "10:00:01.001", "%H:%M:%S.%f", "HH:MM:SS.mmm")
    monkeypatch.setattr(dataset, "_generate_times", lambda rng, task_type: times)

    item = dataset[0]
    assert item["answer"] == "00:00:01.001"
    assert dataset.score_answer(item["answer"], item) == 1.0
    assert dataset.score_answer(item["answer"] + ":20", item) == 0.0


def test_timezone_conversion_preserves_elapsed_duration():
    config = TimeIntervalsConfig(
        size=1,
        seed=44,
        task_types=["datetime_tz"],
        max_date_difference_days=1,
        max_time_difference_seconds=60,
    )
    dataset = TimeIntervalsDataset(config)
    item = dataset[0]
    # These seeded draws choose a 15-second elapsed time and change the
    # offset from -0900 to +0600. Changing only the timezone label moves
    # the end instant 15 hours backwards instead of displaying it locally.
    assert item["metadata"]["start_time"] == "2153-08-05 12:14:18-09:00"
    assert item["metadata"]["end_time"] == "2153-08-06 03:14:33+06:00"
    assert item["answer"] == "0 days, 00:00"
    assert dataset.score_answer(item["answer"], item) == 1.0


def test_timezone_durations_within_curriculum_bounds():
    config = TimeIntervalsConfig(
        size=500,
        seed=42,
        task_types=["datetime_tz"],
        max_date_difference_days=1,
        max_time_difference_seconds=60,
    )
    dataset = TimeIntervalsDataset(config)
    checked = 0
    for item in dataset:
        metadata = item["metadata"]
        if "%z" not in metadata["format"]:
            continue
        start = datetime.fromisoformat(metadata["start_time"])
        end = datetime.fromisoformat(metadata["end_time"])
        if start.utcoffset() != end.utcoffset():
            checked += 1
        elapsed = (end - start).total_seconds()
        max_elapsed = 86400 * config.max_date_difference_days + config.max_time_difference_seconds
        assert 0 <= elapsed <= max_elapsed
        assert dataset.score_answer(item["answer"], item) == 1.0
    assert checked > 0
