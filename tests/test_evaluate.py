"""Tests for model_testing/evaluate.py. Run with: .venv/bin/python -m pytest tests/

The metric tests use hand-built trajectories on a real track (seed 0), where the answer is known.
"""

import math

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.envs.box2d.car_racing import TRACK_WIDTH as W

from il.episodes import car_state, end_reason, make_step, save_episode
from il.speed_control import SpeedControl
from il.teleop import FIRST_TRAIN_SEED
from il.tune_speed_control import pursuit
from model_testing.evaluate import (
    SPLITS, STALL_STEPS, centerline, drive, episode_metrics, frontier, mean_ci, proportion_ci,
    replay_demo, summarize,
)

SEED = 0


@pytest.fixture(scope="module")
def env():
    env = gym.make("CarRacingObstacles-v0")
    env.reset(seed=SEED)
    return env.unwrapped


@pytest.fixture(scope="module")
def track(env):
    return np.array([(beta, x, y) for _, beta, x, y in env.track])


@pytest.fixture(scope="module")
def k(env):
    """Track index of a real obstacle position: on a straight, as the env places them."""
    return env.obstacles[1]["track_idx"]


def left_normal(track, i):
    """Unit vector pointing left of the direction of travel along segment i."""
    seg = track[(i + 1) % len(track), 1:] - track[i, 1:]
    return np.array([-seg[1], seg[0]]) / np.linalg.norm(seg)


def midpoints(track, idx, offset=0.0):
    """Positions at the middle of the given segments, offset sideways (+ = left)."""
    a, b = track[idx, 1:], track[(np.asarray(idx) + 1) % len(track), 1:]
    normals = np.array([left_normal(track, i) for i in idx])
    return (a + b) / 2 + offset * normals


def episode(track, position, steer=None, wheels=None, obstacles=(), tiles=0):
    T = len(position)
    return {
        "seed": SEED, "end_reason": "test", "position": np.asarray(position),
        "steer": np.zeros(T) if steer is None else np.asarray(steer, dtype=float),
        "wheels_on_road": np.ones((T, 4), dtype=bool) if wheels is None else wheels,
        "track": track, "straight": np.ones(len(track), dtype=bool),
        "tiles_visited": tiles, "obstacles": list(obstacles),
    }


def obstacle(track, k, hit=False):
    _, x, y = track[k]
    return {"x": x, "y": y, "track_idx": k, "hit": hit}


def test_centerline_sign_and_distance(track):
    idx = np.arange(len(track))
    for offset in (0.0, 0.5 * W, -0.5 * W):
        i, u, d = centerline(track, midpoints(track, idx, offset))
        assert np.array_equal(i, idx), "nearest segment is the one we're beside"
        assert np.allclose(u, 0.5)
        assert np.allclose(d, offset), "+ = left"


def test_driving_the_centerline(track):
    n = len(track)
    lap = np.concatenate([track[:, 1:], track[:1, 1:]])  # every point, back to the start
    row, _ = episode_metrics(episode(track, lap, tiles=n))
    assert row["center_dev"] == pytest.approx(0, abs=1e-9)
    assert row["tiles_frac"] == 1.0
    assert row["wheels_on_road"] == 4.0
    assert row["first_offroad_step"] == len(lap) and not row["left_road"]
    i, u, _ = centerline(track, lap)
    assert frontier(i + u, n)[-1] == pytest.approx(n), "one full lap"


def test_constant_offset_center_dev(track):
    idx = np.arange(len(track))
    row, _ = episode_metrics(episode(track, midpoints(track, idx, -0.5 * W)))
    assert row["center_dev"] == pytest.approx(0.5)


def test_obstacle_zone_excluded_from_center_dev(track, k):
    # Centerline everywhere except a swerve to 0.6 W right by the obstacle: center_dev stays 0.
    idx = np.arange(len(track))
    offset = np.where((idx >= k - 10) & (idx <= k + 1), -0.6 * W, 0.0)  # 10 points = 35 units before
    pos = midpoints(track, idx) + offset[:, None] * np.array([left_normal(track, i) for i in idx])
    row, _ = episode_metrics(episode(track, pos, obstacles=[obstacle(track, k)]))
    assert row["center_dev"] == pytest.approx(0, abs=1e-9)


def test_frontier_ignores_backwards_and_shortcuts(track):
    n = len(track)
    reversing = (-np.arange(40.0)) % n  # 0, n-1, n-2, ...: backwards from the start
    assert frontier(reversing, n).max() == 0, "driving backwards is never progress"
    f = frontier(np.array([0, 1, 2, 3, 100, 101, 102, 4, 5]), n)
    assert list(f) == [0, 1, 2, 3, 3, 3, 3, 4, 5], "a jump of 97 points is not progress"
    assert list(frontier(np.array([n - 2, n - 1, 0.5]), n)) == [0, 0, 0.5], "behind the start: no progress"


def test_offroad_excursion(track):
    T = 100
    pos = midpoints(track, np.arange(T) % len(track))
    wheels = np.ones((T, 4), dtype=bool)
    wheels[20:25, 2:] = False  # two wheels on the grass: still on the road
    wheels[30:40] = False  # all four off: left the road at step 30
    row, _ = episode_metrics(episode(track, pos, wheels=wheels))
    assert row["first_offroad_step"] == 30 and row["left_road"]
    assert row["wheels_on_road"] == pytest.approx((4 * T - 2 * 5 - 4 * 10) / T)


@pytest.mark.parametrize("offset, hit, outcome", [
    (0.5 * W, False, "left"), (-0.5 * W, False, "right"), (0.2 * W, True, "hit"),
])
def test_pass_side(track, k, offset, hit, outcome):
    idx = np.arange(k + 20)
    row, rows = episode_metrics(episode(track, midpoints(track, idx, offset),
                                        obstacles=[obstacle(track, k, hit)]))
    assert rows[0]["outcome"] == outcome
    assert rows[0]["d_obs"] == pytest.approx(offset, abs=0.1)  # measured within half a segment
    assert (row["reached"], row["hits"], row["left"], row["right"], row["off_road"]) == (
        1, outcome == "hit", outcome == "left", outcome == "right", 0)


def test_pass_while_off_road(track, k):
    # Progress passes the box while the car is on the grass: neither a left nor a right pass.
    idx = np.arange(k + 20)
    wheels = np.ones((len(idx), 4), dtype=bool)
    wheels[k - 5:] = False
    row, rows = episode_metrics(episode(track, midpoints(track, idx, 1.5 * W), wheels=wheels,
                                        obstacles=[obstacle(track, k)]))
    assert rows[0]["outcome"] == "off_road"
    assert (row["reached"], row["left"], row["right"], row["off_road"]) == (1, 0, 0, 1)


def test_unreached_obstacle(track, k):
    row, rows = episode_metrics(episode(track, midpoints(track, np.arange(k - 20)),
                                        obstacles=[obstacle(track, k, hit=False)]))
    assert rows[0]["outcome"] == "not_reached" and math.isnan(rows[0]["d_obs"])
    assert row["reached"] == 0


def test_steering_metrics(track):
    steer = [0.0, 0.5, -0.5, -0.5]
    row, _ = episode_metrics(episode(track, midpoints(track, np.arange(4)), steer=steer))
    assert row["jerk"] == pytest.approx((0.5 + 1.0 + 0.0) / 3)
    assert row["straight_steer"] == pytest.approx(1.5 / 4), "all points straight, no obstacles"


def test_summary_statistics():
    m = mean_ci([1.0, 2.0, 3.0])
    half = 4.30 * 1.0 / math.sqrt(3)  # t(2 df) * std / sqrt(n)
    assert (m["mean"], m["low"], m["high"], m["n"]) == pytest.approx((2.0, 2 - half, 2 + half, 3))
    p = proportion_ci(0, 50)
    assert p["mean"] == 0 and p["low"] == pytest.approx(0, abs=1e-12) and 0.05 < p["high"] < 0.08, \
        "Wilson: 0 of 50 still allows a few percent"
    rows = [
        {"tiles_frac": 1, "wheels_on_road": 4, "center_dev": 0.1, "jerk": 0, "straight_steer": 0,
         "first_offroad_step": 500, "left_road": True, "reached": 5, "hits": 1, "left": 3, "right": 1},
        {"tiles_frac": 1, "wheels_on_road": 4, "center_dev": 0.1, "jerk": 0, "straight_steer": 0,
         "first_offroad_step": 900, "left_road": False, "reached": 2, "hits": 0, "left": 0, "right": 2},
    ]
    s = summarize(rows)
    assert s["hit_rate"]["mean"] == 1 / 7, "pooled: 1 hit / 7 reached"
    assert s["left_frac"]["mean"] == 3 / 6, "clean passes only"
    assert s["first_offroad_step"]["never_left"] == 1


def test_replay_demo_reproduces_the_recording(tmp_path):
    # Record a short episode the way teleop does, then re-drive it as the human baseline does.
    env = SpeedControl(gym.make("CarRacingObstacles-v0", max_episode_steps=150))
    obs, _ = env.reset(seed=1234)
    steps = []
    for t in range(150):
        action = np.array([0.3 * math.sin(t / 10)], dtype=np.float32)
        state = car_state(env)
        next_obs, reward, terminated, truncated, info = env.step(action)
        steps.append(make_step(obs, action, state, reward, info))
        obs = next_obs
    path = save_episode(tmp_path, steps, env, 1234, end_reason(terminated, truncated, info),
                        terminated, truncated, False, source="test")
    ep, meta = replay_demo(path)  # asserts the positions match exactly
    assert ep["end_reason"] == "time_limit"
    assert ep["wheels_on_road"].shape == (150, 4)
    assert ep["tiles_visited"] == env.unwrapped.tile_visited_count
    assert ep["obstacles"] == env.unwrapped.obstacles


def test_drive_reads_state_before_the_step():
    env = SpeedControl(gym.make("CarRacingObstacles-v0", max_episode_steps=50))
    ep = drive(env, SEED, lambda obs, t: 0.0)
    env.reset(seed=SEED)
    assert tuple(ep["position"][0]) == tuple(env.unwrapped.car.hull.position), "step 0 = the start"
    assert len(ep["steer"]) == 50 and ep["end_reason"] == "time_limit"


def test_splits_are_disjoint_evaluation_seeds():
    dev, test = set(SPLITS["dev"]), set(SPLITS["test"])
    assert not dev & test
    assert max(dev | test) < FIRST_TRAIN_SEED, "demos are recorded on seeds >= FIRST_TRAIN_SEED"


@pytest.mark.parametrize("percent, reason", [(0.95, "lap_finished"), (1.0, "lap_incomplete")])
def test_one_lap_even_if_the_env_would_keep_going(percent, reason):
    # A car that skips tiles: mark 10 as already visited, so they never count (~97% of the lap).
    # The env alone finishes only at 100% (it never applies its 95% rule, see the docstring), so
    # drive() stops at the start line and applies the rule: finished at the default 0.95,
    # incomplete if 100% is required. Either way, exactly one lap.
    env = SpeedControl(gym.make("CarRacingObstacles-v0", lap_complete_percent=percent, max_episode_steps=3000))

    def steer(obs, t):
        if t == 0:
            for tile in env.unwrapped.road[100:110]:
                tile.road_visited = True
        return pursuit(env)[0]

    ep = drive(env, SEED, steer)
    assert ep["end_reason"] == reason
    n = len(ep["track"])
    assert ep["tiles_visited"] == n - 10
    i, u, _ = centerline(ep["track"], ep["position"])
    assert frontier(i + u, n)[-1] == pytest.approx(n, abs=1), "stopped at the start line, not a lap later"


def test_stalled_car_ends_early():
    # Full left lock from the start: the car spins in circles and never makes progress.
    env = SpeedControl(gym.make("CarRacingObstacles-v0", max_episode_steps=3000))
    ep = drive(env, SEED, lambda obs, t: -1.0)
    assert ep["end_reason"] == "stalled"
    assert len(ep["steer"]) < 3 * STALL_STEPS
