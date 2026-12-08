"""Tests for HG-DAgger: model_testing/dagger.py's step and stats, the expert mask in
models/dataset.py, and --extra-data in models/train.py. Run with: .venv/bin/python -m pytest tests/

No window: the pygame loop in dagger.drive() is thin; what it relies on is tested here.
"""

import gymnasium as gym
import numpy as np
import pytest

from il.episodes import load_episode, save_episode
from il.speed_control import SpeedControl
from il.teleop import TrackpadSteering
from il.teleop import FIRST_TRAIN_SEED
from il.tune_speed_control import pursuit
from model_testing.dagger import (dagger_step, episode_stats, log_no_takeover, mine_seeds,
                                  no_takeover_episodes, random_training_seeds, round_of, stats,
                                  take_over)
from models.dataset import Episodes, training_frames
from tests.test_train import data, run  # noqa: F401  (data is a fixture: 5 plain 40-step demos)

SEED = 1000


def record(folder, n_steps=30, human_frames=range(10, 20), policy_steer=0.3, seed=SEED):
    """One HG-DAgger episode saved to folder: the policy steers policy_steer, except on
    human_frames, where the human takes over and turns the wheel left."""
    env = SpeedControl(gym.make("CarRacingObstacles-v0", max_episode_steps=n_steps))
    obs, _ = env.reset(seed=seed)
    wheel = TrackpadSteering(sensitivity=0.01, centering=0.0)
    steps, human, steer = [], False, 0.0
    for t in range(n_steps):
        if (t in human_frames) != human:  # Tab
            human = not human
            if human:
                take_over(wheel, steer)
        obs, step, terminated, truncated, info = dagger_step(env, obs, [policy_steer], human, wheel, dx=-5)
        steps.append(step)
        steer = float(step["action"][0])
    path = save_episode(folder, steps, env, seed, "time_limit", terminated, truncated, False, source="dagger")
    env.close()
    return path


def test_step_records_who_steered_and_the_policy_everywhere(tmp_path):
    arrays, meta = load_episode(record(tmp_path))
    expert = np.zeros(30, dtype=bool)
    expert[10:20] = True
    assert arrays["expert"].dtype == bool and np.array_equal(arrays["expert"], expert)
    assert arrays["policy_action"].shape == (30, 1) and arrays["policy_action"].dtype == np.float32
    assert np.all(arrays["policy_action"] == np.float32(0.3)), "the policy's output on every frame"
    assert np.all(arrays["action"][~expert] == np.float32(0.3)), "the policy drove these"
    # The takeover starts from the policy's steering (0.3), then the wheel moves left 0.05 a frame.
    assert arrays["action"][10:20, 0] == pytest.approx(0.3 - 0.05 * np.arange(1, 11), abs=1e-6)


def test_take_over_starts_from_the_current_steering():
    wheel = TrackpadSteering(sensitivity=0.01, centering=0.0)
    take_over(wheel, -0.4)
    assert wheel.update(0) == pytest.approx(-0.4), "no jump to 0 at the handover"


def test_round_of():
    assert round_of("data/dagger/r1") == 1
    assert round_of("data/dagger/r12/") == 12
    assert round_of("data/dagger") is None


def test_training_frames():
    plain = {"action": np.zeros((5, 1))}
    assert training_frames(plain).all(), "teleop demos: every frame is the human's"
    expert = np.array([0, 1, 1, 1, 0, 0, 1, 1, 0, 1], dtype=bool)
    ep = {"action": np.zeros((10, 1)), "expert": expert}
    assert np.array_equal(training_frames(ep), expert)
    # Drop the first 2 frames of each takeover; a takeover shorter than that disappears.
    assert np.array_equal(training_frames(ep, skip_after_takeover=2),
                          np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=bool))
    none = {"action": np.zeros((4, 1)), "expert": np.zeros(4, dtype=bool)}
    assert not training_frames(none).any()


def test_episodes_loads_only_human_frames(tmp_path, data):  # noqa: F811
    dagger = record(tmp_path / "dagger")
    no_takeover = record(tmp_path / "dagger", human_frames=())
    plain = sorted(data.glob("*.npz"))[0]
    ds = Episodes([plain, dagger, no_takeover])
    assert ds.counts == [40, 10, 0]
    assert len(ds) == 50
    assert np.array_equal(ds.labels[40:], load_episode(dagger)[0]["action"][10:20])
    assert Episodes([dagger], skip_after_takeover=3).counts == [7]


def test_extra_data_adds_to_training_only(tmp_path, data):  # noqa: F811
    folder = tmp_path / "dagger" / "r1"
    record(folder)
    record(folder, seed=SEED + 1, human_frames=range(5, 9))
    base = run(data, tmp_path, name="base")
    sidecar = run(data, tmp_path, name="d1", extra_data=[folder], skip_after_takeover=1)
    assert sidecar["test_files"] == base["test_files"], "held-out set unchanged"
    assert sidecar["train_files"] == base["train_files"]
    assert (sidecar["extra_episodes"], sidecar["extra_frames"]) == (2, 9 + 3)
    assert sidecar["train_frames"] == base["train_frames"] + 12
    assert sidecar["extra_data"] == [str(folder)] and sidecar["skip_after_takeover"] == 1
    assert base["extra_episodes"] == 0 and base["extra_frames"] == 0


def test_extra_data_must_have_episodes(tmp_path, data):  # noqa: F811
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        run(data, tmp_path, extra_data=[tmp_path / "empty"])


def test_stats(tmp_path, capsys):
    arrays, _ = load_episode(record(tmp_path / "r1"))
    r = episode_stats(arrays)
    assert (r["steps"], r["takeovers"], r["human"]) == (30, 1, 10)
    assert r["disagreement"] == pytest.approx(np.mean(0.05 * np.arange(1, 11)), abs=1e-6)
    record(tmp_path / "r1", seed=SEED + 1, human_frames=())
    stats([tmp_path / "r1"])
    out = capsys.readouterr().out
    assert "takeovers: 1, 20.0 per 1,000 policy steps" in out  # 1 takeover, 60 - 10 policy steps
    assert "human frames: 10 (16.7%)" in out


def test_episodes_without_takeovers_are_counted_not_saved(tmp_path, capsys):
    folder = tmp_path / "r1"
    record(folder)  # 30 steps, 10 of them yours
    log_no_takeover(folder, seed=SEED + 1, steps=70, end_reason="lap_finished", policy="p", round=1)
    assert [e["steps"] for e in no_takeover_episodes(folder)] == [70]
    assert len(list(folder.glob("*.npz"))) == 1, "the log isn't an episode file"
    stats([folder])
    out = capsys.readouterr().out
    assert "2 episodes (1 without takeovers, not saved), 100 steps" in out
    assert "takeovers: 1, 11.1 per 1,000 policy steps" in out  # 1 takeover / (100 - 10) policy steps


def test_random_training_seeds_are_distinct_training_seeds():
    seeds = random_training_seeds(200, np.random.default_rng(0))
    assert len(set(seeds)) == 200
    assert min(seeds) >= FIRST_TRAIN_SEED, "never an evaluation seed"


def test_mine_reports_each_seed_with_its_end_reason():
    env = SpeedControl(gym.make("CarRacingObstacles-v0", max_episode_steps=3000))
    # Full left lock spins in circles: stalled. Pursuit follows the centerline: lap_finished.
    spun = list(mine_seeds(env, [SEED, SEED + 1], lambda obs, t: -1.0))
    assert spun == [(SEED, "stalled"), (SEED + 1, "stalled")]
    assert list(mine_seeds(env, [SEED], lambda obs, t: pursuit(env)[0])) == [(SEED, "lap_finished")]
    env.close()
