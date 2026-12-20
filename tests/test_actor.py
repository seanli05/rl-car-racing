"""Tests for model_testing/watch.py's Actor: how a checkpoint's predictions become one action per step.
Run with: .venv/bin/python -m pytest tests/
"""

import numpy as np
import pytest
import torch
from torch import nn

from model_testing.evaluate import drive
from model_testing.watch import Actor, act
from models.mog_action_chunking import NN as ChunkMoG

OBS = np.zeros((96, 96, 3), dtype=np.uint8)


class CountingChunks(nn.Module):
    """A chunk model whose n-th prediction (from 0) is [10n, 10n + 1, ..., 10n + 3] / 100."""
    HORIZON = 4

    def __init__(self):
        super().__init__()
        self.calls = 0

    def predict(self, x):
        out = (10 * self.calls + torch.arange(self.HORIZON, dtype=torch.float32)) / 100
        self.calls += 1
        return out.unsqueeze(0)  # (1, H)


class Single(nn.Module):
    """A single-action model like the MSE CNNs: forward() is the steering, (B, 1)."""

    def forward(self, x):
        return torch.full((len(x), 1), 0.25)


def steps(actor, n):
    return [round(float(actor(OBS)[0]) * 100) for _ in range(n)]


def test_default_executes_each_chunk_whole_then_predicts_again():
    model = CountingChunks()
    assert steps(Actor(model, "cpu"), 6) == [0, 1, 2, 3, 10, 11]
    assert model.calls == 2


def test_horizon_executes_only_the_first_actions_of_each_chunk():
    model = CountingChunks()
    assert steps(Actor(model, "cpu", horizon=2), 6) == [0, 1, 10, 11, 20, 21]
    assert steps(Actor(CountingChunks(), "cpu", horizon=1), 3) == [0, 10, 20]


def test_reset_drops_the_chunk_in_progress():
    actor = Actor(CountingChunks(), "cpu")
    assert steps(actor, 2) == [0, 1]
    actor.reset()
    assert steps(actor, 2) == [10, 11]


def test_steer_fn_starts_a_fresh_chunk_each_episode():
    actor = Actor(CountingChunks(), "cpu")
    assert [round(actor.steer_fn(OBS, t) * 100) for t in range(3)] == [0, 1, 2]
    assert [round(actor.steer_fn(OBS, t) * 100) for t in range(2)] == [10, 11]  # new episode at t = 0


def test_horizon_out_of_range_is_an_error():
    for h in (0, 5):
        with pytest.raises(ValueError, match="1-4"):
            Actor(CountingChunks(), "cpu", horizon=h)
    with pytest.raises(ValueError, match="single actions"):
        Actor(Single(), "cpu", horizon=2)


def test_single_action_models_predict_every_step():
    actor = Actor(Single(), "cpu")
    assert actor.horizon == 1 and actor.model_horizon is None
    assert actor(OBS).tolist() == [0.25] and act(Single(), OBS, "cpu").tolist() == [0.25]


def test_actions_are_clipped_and_shaped_for_the_env():
    class Wild(CountingChunks):
        def predict(self, x):
            return torch.tensor([[3.0, -3.0, 0.5, 0.0]])
    actor = Actor(Wild(), "cpu")
    out = [actor(OBS) for _ in range(4)]
    assert [a.tolist() for a in out] == [[1.0], [-1.0], [0.5], [0.0]]
    assert all(a.shape == (1,) and a.dtype == np.float32 for a in out)


def test_the_chunk_mog_drives_an_episode():
    """The real chunk model, untrained, through evaluate.drive: one prediction per `horizon` steps."""
    import gymnasium as gym

    import il.obstacles  # noqa: F401  registers CarRacingObstacles-v0
    from il.speed_control import SpeedControl

    torch.manual_seed(0)
    model = ChunkMoG().eval()
    calls, predict = [], model.predict
    model.predict = lambda x: calls.append(1) or predict(x)  # count predictions
    env = SpeedControl(gym.make("CarRacingObstacles-v0", max_episode_steps=25))
    ep = drive(env, 1000, Actor(model, "cpu", horizon=10).steer_fn)
    env.close()
    assert len(ep["steer"]) == 25 and len(calls) == 3  # steps 0, 10, 20
