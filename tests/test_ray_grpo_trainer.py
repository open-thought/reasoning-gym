"""Regression tests for RayGRPOTrainer validation scoring."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

import reasoning_gym
from reasoning_gym.coaching.curriculum_config import CurriculumAttributeConfig, CurriculumExperimentConfig
from reasoning_gym.coaching.experiment import CurriculumExperiment
from reasoning_gym.composite import CompositeDataset, DatasetSpec


def _load_ray_grpo_trainer(monkeypatch):
    """Import training/trainers/ray_grpo_trainer.py without requiring optional training deps."""

    class FakeBaseTrainer:
        def __init__(self, config, tokenizer, *args):
            self.config = config
            self.tokenizer = tokenizer
            self.reward_fn = args[-2]
            self.val_reward_fn = args[-1]

    torch_stub = MagicMock()
    torch_stub.float32 = np.float32
    torch_stub.Tensor = np.ndarray
    torch_stub.zeros_like = lambda arr, dtype=None: np.zeros_like(arr, dtype=dtype)

    ray_trainer_stub = MagicMock()
    ray_trainer_stub.RayPPOTrainer = FakeBaseTrainer

    for name in (
        "omegaconf",
        "rewards",
        "torchdata",
        "torchdata.stateful_dataloader",
        "utils",
        "verl",
        "verl.trainer",
        "verl.trainer.ppo",
        "verl.utils",
        "verl.utils.dataset",
        "verl.utils.dataset.rl_dataset",
    ):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "verl.trainer.ppo.ray_trainer", ray_trainer_stub)

    trainer_path = Path(__file__).resolve().parents[1] / "training" / "trainers" / "ray_grpo_trainer.py"
    spec = importlib.util.spec_from_file_location("ray_grpo_trainer_under_test", trainer_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RayGRPOTrainer


class _FakeTokenizer:
    def decode(self, token_ids):
        return "".join(chr(int(t)) for t in token_ids if int(t) > 0)


def _make_batch(responses: list[str], indices: list[int]):
    max_len = max(len(r) for r in responses)
    items = []
    for text, idx in zip(responses, indices):
        prompt_ids = np.array([ord("Q")], dtype=np.int64)
        codes = [ord(c) for c in text]
        resp_ids = np.zeros(max_len, dtype=np.int64)
        resp_ids[: len(codes)] = codes
        attn = np.array([1] + [1] * len(codes) + [0] * (max_len - len(codes)), dtype=np.int64)
        items.append(
            SimpleNamespace(
                batch={"prompts": prompt_ids, "responses": resp_ids, "attention_mask": attn},
                non_tensor_batch={"index": idx},
            )
        )

    class _Batch:
        batch = {"responses": np.stack([item.batch["responses"] for item in items])}

        def __len__(self):
            return len(items)

        def __getitem__(self, i):
            return items[i]

    return _Batch()


def _make_trainer(RayGRPOTrainer, train_dataset, val_dataset):
    config = SimpleNamespace(
        curriculum=SimpleNamespace(enabled=False, last_k=None),
        reward=SimpleNamespace(use_accuracy=True, secondary_rewards=[]),
    )
    return RayGRPOTrainer(config, _FakeTokenizer(), train_dataset, val_dataset, {}, None, None)


def test_val_reward_fn_scores_against_val_dataset(monkeypatch):
    """Validation rollouts must be graded against val_dataset (seed=2), not train_dataset (seed=1)."""
    RayGRPOTrainer = _load_ray_grpo_trainer(monkeypatch)

    specs = [DatasetSpec(name="basic_arithmetic", weight=1.0, config={})]
    train_data = reasoning_gym.create_dataset("composite", seed=1, size=10, datasets=specs)
    val_data = reasoning_gym.create_dataset("composite", seed=2, size=10, datasets=specs)
    trainer = _make_trainer(
        RayGRPOTrainer,
        SimpleNamespace(data=train_data, experiment=None),
        SimpleNamespace(data=val_data, experiment=None),
    )

    indices = list(range(10))
    val_batch = _make_batch([f"<answer>{val_data[i]['answer']}</answer>" for i in indices], indices)
    assert np.allclose(trainer.val_reward_fn(val_batch).sum(axis=-1), 1.0)

    train_batch = _make_batch([f"<answer>{train_data[i]['answer']}</answer>" for i in indices], indices)
    assert np.allclose(trainer.reward_fn(train_batch).sum(axis=-1), 1.0)


def test_val_reward_fn_does_not_pollute_curriculum_scoreboard(monkeypatch):
    """Validation scoring must not write scores into train_dataset.experiment.score_board."""
    RayGRPOTrainer = _load_ray_grpo_trainer(monkeypatch)

    curriculum_cfg = CurriculumExperimentConfig(
        curricula={"basic_arithmetic": CurriculumAttributeConfig(weight=1.0, attribute_levels={"*": 0})}
    )
    train_experiment = CurriculumExperiment(name="test", config=curriculum_cfg, size=10, seed=1)
    val_composite = CompositeDataset(config=replace(train_experiment.composite.config, seed=2))
    trainer = _make_trainer(
        RayGRPOTrainer,
        SimpleNamespace(data=train_experiment.composite, experiment=train_experiment),
        SimpleNamespace(data=val_composite, experiment=None),
    )

    indices = list(range(10))
    val_batch = _make_batch([f"<answer>{val_composite[i]['answer']}</answer>" for i in indices], indices)
    assert np.allclose(trainer.val_reward_fn(val_batch).sum(axis=-1), 1.0)
    assert train_experiment.score_board.scores == {}

    train_batch = _make_batch([f"<answer>{train_experiment.composite[i]['answer']}</answer>" for i in indices], indices)
    assert np.allclose(trainer.reward_fn(train_batch).sum(axis=-1), 1.0)
    assert len(train_experiment.score_board.scores["basic_arithmetic"]) == 10
