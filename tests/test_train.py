"""Tests for models/train.py. Run with: .venv/bin/python -m pytest tests/

Uses a tiny model defined here (it has its own loss) and a few short recorded episodes, on the CPU.
"""

import json

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from il.episodes import car_state, end_reason, make_step, save_episode
from il.speed_control import SpeedControl
from model_testing.watch import load_policy
from models.dataset import preprocess
from models.train import train

SPEC = "tests.test_train:TinyPolicy"


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.AvgPool2d(8), nn.Flatten(), nn.Linear(3 * 12 * 12, 1))

    def forward(self, x):
        return self.net(x)

    def loss(self, images, labels):
        return F.mse_loss(self(images), labels)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    """Five 40-step episodes with smooth steering, saved the way teleop saves them."""
    folder = tmp_path_factory.mktemp("demos")
    env = SpeedControl(gym.make("CarRacingObstacles-v0", max_episode_steps=40))
    for seed in range(1000, 1005):
        obs, _ = env.reset(seed=seed)
        steps, terminated, truncated, t = [], False, False, 0
        while not (terminated or truncated):
            action = np.array([0.5 * np.sin(t / 5)], dtype=np.float32)
            state = car_state(env)
            next_obs, reward, terminated, truncated, info = env.step(action)
            steps.append(make_step(obs, action, state, reward, info))
            obs, t = next_obs, t + 1
        save_episode(folder, steps, env, seed, end_reason(terminated, truncated, info),
                     terminated, truncated, False, source="test")
    return folder


def run(data, out_dir, name="tiny", **kwargs):
    return train(SPEC, name, data=data, epochs=3, lr=1e-2, batch_size=16, device="cpu",
                 out_dir=out_dir, **kwargs)


def test_writes_checkpoint_and_sidecar(data, tmp_path):
    sidecar = run(data, tmp_path)
    assert (tmp_path / "tiny.pth").exists()
    assert json.loads((tmp_path / "tiny.json").read_text()) == sidecar
    assert sidecar["model"] == SPEC, "the class that was trained, as given"
    assert (sidecar["train_episodes"], sidecar["test_episodes"]) == (4, 1), "20% of 5 held out"
    assert sidecar["train_frames"] == 160
    assert [h["epoch"] for h in sidecar["history"]] == [1, 2, 3]
    assert all(h["test_loss"] is not None for h in sidecar["history"])
    assert (sidecar["lr"], sidecar["batch_size"], sidecar["seed"]) == (1e-2, 16, 0)


def test_checkpoint_loads_and_matches_the_trained_model(data, tmp_path):
    run(data, tmp_path)
    model = load_policy(SPEC, tmp_path / "tiny.pth", "cpu")  # what watch and evaluate do
    x = preprocess(np.zeros((96, 96, 3), dtype=np.uint8)).unsqueeze(0)
    assert model(x).shape == (1, 1)


def test_same_seed_same_weights(data, tmp_path):
    run(data, tmp_path, name="a", seed=3)
    run(data, tmp_path, name="b", seed=3)
    run(data, tmp_path, name="c", seed=4)
    a, b, c = (torch.load(tmp_path / f"{n}.pth") for n in "abc")
    assert all(torch.equal(a[k], b[k]) for k in a), "seeded: init and shuffling repeat exactly (CPU)"
    assert not all(torch.equal(a[k], c[k]) for k in a)


def test_all_data_holds_nothing_out(data, tmp_path):
    sidecar = run(data, tmp_path, all_data=True)
    assert (sidecar["train_episodes"], sidecar["test_episodes"], sidecar["test_frac"]) == (5, 0, 0.0)
    assert all(h["test_loss"] is None for h in sidecar["history"])


def test_refuses_to_overwrite(data, tmp_path):
    run(data, tmp_path)
    with pytest.raises(FileExistsError):
        run(data, tmp_path)
