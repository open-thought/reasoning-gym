"""Check the GRPO dataset split without loading the training stack."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.mark.parametrize("script", ["training/train_grpo.py", "examples/veRL/grpo_train.py"])
@pytest.mark.parametrize("size", [1, 17])
def test_grpo_dataset_seed_ranges_do_not_overlap(monkeypatch, script, size):
    for name in (
        "hydra",
        "omegaconf",
        "ray",
        "torch",
        "torchdata.stateful_dataloader",
        "trainers",
        "transformers",
        "utils",
        "verl",
        "verl.utils.torch_functional",
        "verl.utils.dataset.rl_dataset",
        "verl.utils.model",
    ):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    monkeypatch.setitem(sys.modules, "torch.utils.data", SimpleNamespace(Dataset=object))
    monkeypatch.setitem(sys.modules, "verl.trainer.ppo.ray_trainer", SimpleNamespace(RayPPOTrainer=object))

    path = Path(__file__).resolve().parents[1] / script
    spec = importlib.util.spec_from_file_location("grpo_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Keep dataset generation real and stop before tokenization.
    module.make_dataset = lambda tokenizer, source, prompt, **kwargs: source
    config = SimpleNamespace(
        curriculum=SimpleNamespace(enabled=False),
        reasoning_gym=SimpleNamespace(
            developer_prompt="DeepSeekZero", dataset_size=size, datasets={"basic_arithmetic": MagicMock(weight=1.0)}
        ),
        data=SimpleNamespace(max_prompt_length=1024),
    )
    train, validation = module.prepare_datasets(config, tokenizer=None)
    assert len(train) == len(validation) == size
    assert train.seed == 1
    assert validation.seed >= train.seed + size
    # A different composite seed alone is insufficient if child seeds are reused.
    assert validation.datasets["basic_arithmetic"].seed >= train.datasets["basic_arithmetic"].seed + size
