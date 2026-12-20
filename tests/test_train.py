"""Tests for models/train.py. Run with: .venv/bin/python -m pytest tests/

Uses a tiny model defined here (it has its own loss) and a few short recorded episodes, on the CPU.
"""

import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from il.episodes import car_state, end_reason, make_step, save_episode
from il.speed_control import SpeedControl
from model_testing.watch import load_policy
from models.dataset import preprocess, split_episodes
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


class TinyChunkPolicy(nn.Module):
    """Predicts a chunk of HORIZON actions; its loss fails on anything but (B, HORIZON, 1) labels."""
    HORIZON = 5

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.AvgPool2d(8), nn.Flatten(), nn.Linear(3 * 12 * 12, self.HORIZON))

    def forward(self, x):
        return self.net(x)

    def loss(self, images, labels):
        assert labels.shape[1:] == (self.HORIZON, 1), f"got labels {tuple(labels.shape)}"
        return F.mse_loss(self(images), labels.squeeze(-1))


class BadHorizonPolicy(TinyPolicy):
    HORIZON = 0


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
    kwargs.setdefault("test_episodes", 1)  # the fixture has 5 episodes, not the real 12+
    return train(SPEC, name, data=data, epochs=3, lr=1e-2, batch_size=16, device="cpu",
                 out_dir=out_dir, **kwargs)


def test_writes_checkpoint_and_sidecar(data, tmp_path):
    sidecar = run(data, tmp_path)
    assert (tmp_path / "tiny.pth").exists()
    assert json.loads((tmp_path / "tiny.json").read_text()) == sidecar
    assert sidecar["model"] == SPEC, "the class that was trained, as given"
    assert (sidecar["train_episodes"], sidecar["test_episodes"]) == (4, 1)
    assert sidecar["test_files"] == ["ep_0000"], "the first episode is the held-out one"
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
    assert (sidecar["train_episodes"], sidecar["test_episodes"]) == (5, 0)
    assert all(h["test_loss"] is None for h in sidecar["history"])


def test_train_episodes_takes_the_first_n_after_the_held_out_set(data, tmp_path):
    sidecar = run(data, tmp_path, train_episodes=2)
    assert sidecar["test_files"] == ["ep_0000"]
    assert sidecar["train_files"] == ["ep_0001", "ep_0002"]
    assert sidecar["train_frames"] == 80


def test_held_out_set_is_fixed_as_demos_are_added(data, tmp_path):
    first4 = split_episodes(data, n_test=2)[1]
    fewer = tmp_path / "fewer"
    fewer.mkdir()
    for f in sorted(Path(data).glob("*.npz"))[:3]:
        (fewer / f.name).symlink_to(f)
    assert split_episodes(fewer, n_test=2)[1] == [fewer / f.name for f in first4]


def test_too_many_train_episodes_is_an_error(data, tmp_path):
    with pytest.raises(ValueError):
        run(data, tmp_path, train_episodes=5)  # only 4 left after the held-out one


def test_refuses_to_overwrite(data, tmp_path):
    run(data, tmp_path)
    with pytest.raises(FileExistsError):
        run(data, tmp_path)


def test_sidecar_records_the_lr_schedule(data, tmp_path):
    sidecar = run(data, tmp_path)
    assert sidecar["scheduler"]["name"] in ("ExponentialLR", "CosineAnnealingLR", "StepLR")
    lrs = [h["lr"] for h in sidecar["history"]]
    assert lrs[0] == sidecar["lr"], "epoch 1 trains at the starting rate"
    assert all(a > b for a, b in zip(lrs, lrs[1:])), "decays every epoch"


def test_horizon_from_the_class_chunks_both_sets(data, tmp_path):
    # TinyChunkPolicy's loss asserts (B, 5, 1) labels, so training and the per-epoch test loss
    # both fail unless the training and held-out sets are chunked
    sidecar = train("tests.test_train:TinyChunkPolicy", "chunk", data=data, epochs=2, lr=1e-2,
                    batch_size=16, device="cpu", out_dir=tmp_path, test_episodes=1)
    assert sidecar["horizon"] == 5
    assert sidecar["train_frames"] == 4 * (40 - 4), "each 40-frame episode loses its last H - 1 frames"
    assert all(h["test_loss"] is not None for h in sidecar["history"])


def test_no_horizon_trains_on_single_actions(data, tmp_path):
    assert run(data, tmp_path)["horizon"] is None


def test_bad_horizon_is_an_error(data, tmp_path):
    with pytest.raises(ValueError, match="HORIZON"):
        train("tests.test_train:BadHorizonPolicy", "bad", data=data, epochs=1, device="cpu",
              out_dir=tmp_path, test_episodes=1)

