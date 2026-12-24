"""The same dataset seed must give the same questions in every Python process."""

import json
import os
import subprocess
import sys

import pytest

SCRIPT = """
import json, sys
import reasoning_gym
data = reasoning_gym.create_dataset(sys.argv[1], size=10, seed=42)
print(json.dumps([item["question"] for item in data]))
"""


def questions(name: str, hash_seed: str) -> list[str]:
    env = {**os.environ, "PYTHONHASHSEED": hash_seed}
    run = subprocess.run([sys.executable, "-c", SCRIPT, name], env=env, capture_output=True, text=True, check=True)
    return json.loads(run.stdout.splitlines()[-1])


@pytest.mark.parametrize("name", ["isomorphic_strings", "polynomial_multiplication", "ransom_note"])
def test_questions_do_not_depend_on_the_hash_seed(name):
    assert questions(name, "1") == questions(name, "2")
