"""Evaluate a steering policy (or the human demos) headlessly and record its metrics in evals/.

Commands:
  rollout  drive a model on the seeds of a split (the same tracks for every model)
  human    re-drive the demos in a dataset folder with their recorded steering: the baseline
  report   table of runs + evals/report.png (metrics across runs, pass-offset and steering histograms)

  .venv/bin/python -m model_testing.evaluate rollout firsttest --note "first CNN"   # -> evals/firsttest/
  .venv/bin/python -m model_testing.evaluate rollout firsttest --episodes 10        # -> evals/firsttest-10ep/
  .venv/bin/python -m model_testing.evaluate human data/plain
  .venv/bin/python -m model_testing.evaluate report                 # every dev run + the human baseline
  .venv/bin/python -m model_testing.evaluate report --split test

Seeds (all inside 0-999, which demos never use; see il/teleop.py's FIRST_TRAIN_SEED):
  dev   0-49     after every training run (default). --episodes N uses the first N, e.g. 10 for a
                 quick check.
  test  500-599  rarely, for final claims. Checking it after every change would tune the models to
                 these tracks and make its numbers optimistic. 600-999 stay unused as a reserve.

One lap per episode. An episode ends at the first of:
  lap_finished    back at the start with > 95% of tiles visited (the env's lap_complete_percent),
                  or every tile visited (the env ends the episode itself then)
  lap_incomplete  back at the start (the in-order progress frontier completed a lap) with <= 95%.
                  We stop either way, so every episode is one attempt at one lap.
                  Why not leave the 95% rule to the env: it checks it only when tile 0 is visited
                  for the first time, and reset() already visits tile 0 (the car starts on it), so
                  the env alone only ever finishes a lap at 100% of tiles.
  off_playfield   drove off the map (env)
  stalled         the frontier hasn't advanced for STALL_STEPS (stuck, spinning, driving backwards)
  time_limit      safety net (max_episode_steps)

Both rollout and human go through drive(): the only difference is where the steering comes from
(the model's act() vs the demo's saved action). The demos lack the env-only facts the metrics need
(wheel contacts, tile count, obstacle hit flags), so human re-simulates them from seed + actions;
the env is deterministic, and the car's path is checked against the saved positions.

Episodes themselves are not kept. Each run is a folder of small, committed files:
  evals/<name>/run.json       what was evaluated (model summary, checkpoint sha256, training sidecar
                              <checkpoint>.json, git commit, eval config, note) + summary
  evals/<name>/episodes.csv   one row per episode
  evals/<name>/obstacles.csv  one row per obstacle: outcome (left/right/hit/off_road/not_reached), d_obs
  evals/<name>/seed0.gif      rollout only: the first 10 s of seed 0, for the dashboard (dashboard/)
run.json records the split and the exact seeds; report only compares runs of one split. A
state_dict can only be loaded into its class, so evaluate a model right after training it.

Metrics. d = signed distance from the hull center to the nearest centerline segment, + = left of
the direction of travel; W = TRACK_WIDTH = 6.67, the road half-width. Obstacle zone = from 60 units
before an obstacle to 10 units after it, along the track.
  tiles_frac          tiles visited / tiles (the env's tile_visited_count)
  wheels_on_road      mean over steps of the number of wheels touching a road tile (0-4; the env's
                      own test: a wheel with no tile gets grass friction)
  hit_rate            obstacles hit / obstacles reached, pooled over episodes
  center_dev          mean |d| / W outside obstacle zones (0 = center, 1 = road edge)
  jerk                mean |steer[t] - steer[t-1]|
  straight_steer      mean |steer| on clear straights (straight by il/obstacles.py's curvature test,
                      outside obstacle zones), where the needed steering is ~0
  first_offroad_step  first step with no wheel on a tile (T if the car never left the road)
  left_frac           clean left passes / clean passes, pooled over episodes
An obstacle is reached when the car's in-order progress (frontier()) passes its track point. At
that step d_obs = the car's signed offset from the box center, across the road (+ = left). The
outcome is hit if the env flagged a hit; else off_road if no wheel was on the road at that step
(progress can pass a box while the car is out on the grass); else left or right by the sign of
d_obs. Clean passes = left + right.
"""

import argparse
import csv
import datetime
import hashlib
import json
import math
import subprocess
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium.envs.box2d.car_racing import TRACK_WIDTH

from il.episodes import end_reason, env_config, load_episode
from il.obstacles import MAX_CURVATURE
from il.replay import make_env as make_env_from_meta
from il.speed_control import SpeedControl
from model_testing.watch import Actor, load_checkpoint
from models.dataset import episode_files

EVALS_DIR = Path("evals")
ZONE_BEFORE, ZONE_AFTER = 60.0, 10.0  # obstacle zone, units along the track (~1.7 s at speed 35)
PROGRESS_GAP = 10  # segments (35 units) the frontier may jump in one step; the car moves ~0.7/step
STALL_STEPS = 500  # 10 s without progress ends the episode
SPLITS = {"dev": range(0, 50), "test": range(500, 600)}  # evaluation seeds; demos use >= 1000
HIT_BAND = 2.6  # |d_obs| below ~this is a hit: box half-size 1.25 + car half-width ~1.4 (plot only)
STEER_BINS = np.linspace(-1, 1, 41)
METRICS = ["tiles_frac", "wheels_on_road", "hit_rate", "center_dev",
           "jerk", "straight_steer", "first_offroad_step", "left_frac"]
PER_EPISODE = ["tiles_frac", "wheels_on_road", "center_dev", "jerk", "straight_steer", "first_offroad_step"]
# 95% two-sided Student t quantiles by degrees of freedom (no scipy). Between entries we use the
# next lower df, which slightly widens the interval: the safe side.
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23,
       12: 2.18, 15: 2.13, 20: 2.09, 25: 2.06, 30: 2.04, 40: 2.02, 60: 2.00, 120: 1.98}


# ---- collecting an episode ----

class Progress:
    """The one-lap and stall rules of the module docstring, for any loop that steps the env.

    Make one right after env.reset(); call update() after every env.step() the env itself didn't
    end. It moves the in-order progress frontier from the car's new position and returns
    "lap_finished" / "lap_incomplete" (back at the start line) or "stalled" (no progress for
    stall_steps; 0 = never), else None. Used by drive() and model_testing/dagger.py.
    """

    def __init__(self, env, stall_steps=STALL_STEPS):
        self.u = env.unwrapped
        self.track = np.array([(beta, x, y) for _, beta, x, y in self.u.track])
        self.n = len(self.track)
        self.stall_steps = stall_steps
        self.f, self.t, self.last_progress = 0.0, 0, 0

    def update(self):
        self.t += 1
        i, frac, _ = centerline(self.track, np.array([self.u.car.hull.position]))
        before, self.f = self.f, advance(self.f, i[0] + frac[0], self.n)
        if self.f > before:
            self.last_progress = self.t
        if self.f >= self.n:  # back at the start, in order: the env's 95% rule, which it never applies itself
            lap = self.u.tile_visited_count / self.n > self.u.lap_complete_percent
            return "lap_finished" if lap else "lap_incomplete"
        if self.stall_steps and self.t - self.last_progress >= self.stall_steps:
            return "stalled"
        return None


def drive(env, seed, steer_fn, max_steps=None):
    """Drive one lap, steer_fn(obs, t) choosing the steering; return what the metrics need.

    The car's position and wheel contacts are read before each env.step: the same instant the
    steering is chosen, as in il/episodes.py. After each step the progress frontier is updated
    from the new position, ending the episode at the start line (lap_finished or
    lap_incomplete) or as stalled (module docstring).
    """
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    progress = Progress(env)
    position, steer, wheels = [], [], []
    reason, t = None, 0
    while reason is None and (max_steps is None or t < max_steps):
        a = float(steer_fn(obs, t))
        position.append(tuple(u.car.hull.position))
        wheels.append([len(w.tiles) > 0 for w in u.car.wheels])
        steer.append(a)
        obs, _, terminated, truncated, info = env.step(np.array([a], dtype=np.float32))
        t += 1
        reason = end_reason(terminated, truncated, info) or progress.update()
    return {
        "seed": seed,
        "end_reason": reason,  # None if max_steps cut it short (a demo that ended with Enter)
        "position": np.array(position),
        "steer": np.array(steer),
        "wheels_on_road": np.array(wheels),
        "track": progress.track,
        "straight": np.array([u._curvature(i) <= MAX_CURVATURE for i in range(len(u.track))]),
        "tiles_visited": u.tile_visited_count,
        "obstacles": [dict(o) for o in u.obstacles],
    }


def replay_demo(path):
    """Re-drive a recorded demo with its saved steering; returns (episode, meta)."""
    arrays, meta = load_episode(path)
    env = make_env_from_meta(meta)
    actions = arrays["action"][:, 0]
    ep = drive(env, meta["seed"], lambda obs, t: actions[t], max_steps=len(actions))
    env.close()
    # A demo that drove past one lap is cut there, like a rollout: compare the part we drove.
    assert np.array_equal(ep["position"], arrays["position"][: len(ep["position"])]), (
        f"{path}: re-simulation diverged from the recording (has the env changed?)"
    )
    ep["end_reason"] = ep["end_reason"] or meta["end_reason"]
    return ep, meta


# ---- metrics ----

def centerline(track, position):
    """Nearest centerline segment for each position: returns (i, u, d), each of shape (T,).

    Segment i runs from track point i to i+1 (the last one wraps to point 0); u in [0, 1] is how far
    along it the nearest point is, so i + u is the car's position in track points. d is the signed
    distance, + = left of the direction of travel (the car drives toward increasing index, and
    steer -1 moves it toward +d).
    """
    a = track[:, 1:]
    ab = np.roll(a, -1, axis=0) - a  # (N, 2) segment vectors
    ap = position[:, None, :] - a[None]  # (T, N, 2) every position relative to every segment start
    u = np.clip((ap * ab).sum(-1) / (ab * ab).sum(-1), 0, 1)
    dist = np.linalg.norm(ap - u[..., None] * ab, axis=-1)
    i = dist.argmin(axis=1)
    rows = np.arange(len(position))
    cross = ab[i, 0] * ap[rows, i, 1] - ab[i, 1] * ap[rows, i, 0]  # > 0: left of the segment
    return i, u[rows, i], np.where(cross >= 0, 1.0, -1.0) * dist[rows, i]


def advance(f, s, n, gap=PROGRESS_GAP):
    """One update of the progress frontier f, given the car's track position s (in track points).

    The frontier is the furthest track position reached in order (unwrapped: n = a lap). It moves
    up to s only if s is 0 to gap points ahead of it, so driving backwards, or jumping onto another
    part of the track (a shortcut across the grass), never advances it.
    """
    ahead = (s - f) % n
    return f + ahead if ahead <= gap else f


def frontier(s, n):
    """The frontier after each step, for a whole trajectory of track positions s."""
    f, out = 0.0, np.empty(len(s))
    for t, x in enumerate(s):
        f = advance(f, x, n)
        out[t] = f
    return out


def obstacle_rel(track, i, u, obstacles):
    """Distance along the track (arc length) from each obstacle, per step: a list of (T,) arrays.

    i, u are centerline()'s; rel < 0 = before the box, 0 = alongside, wrapped to [-lap/2, lap/2).
    """
    seg_len = np.linalg.norm(np.roll(track[:, 1:], -1, axis=0) - track[:, 1:], axis=1)
    start = np.concatenate([[0.0], np.cumsum(seg_len)[:-1]])  # arc length at each track point
    arc, lap = start[i] + u * seg_len[i], seg_len.sum()
    return [(arc - start[o["track_idx"]] + lap / 2) % lap - lap / 2 for o in obstacles]


def episode_metrics(ep):
    """One episode -> (row of per-episode metrics, list of per-obstacle rows)."""
    track, pos, steer, wheels = ep["track"], ep["position"], ep["steer"], ep["wheels_on_road"]
    n, T = len(track), len(steer)
    i, u, d = centerline(track, pos)

    # Obstacle zones, by distance along the track (arc length) from each obstacle.
    zone = np.zeros(T, dtype=bool)
    for rel in obstacle_rel(track, i, u, ep["obstacles"]):
        zone |= (rel >= -ZONE_BEFORE) & (rel <= ZONE_AFTER)

    f = frontier(i + u, n)
    obstacle_rows = []
    for k, o in enumerate(ep["obstacles"]):
        reached = f >= o["track_idx"]
        if reached.any():
            t = int(np.argmax(reached))  # first step alongside the box
            beta = track[o["track_idx"], 0]
            left = np.array([-math.cos(beta), -math.sin(beta)])  # il/obstacles.py: (cos, sin) is right
            d_obs = float((pos[t] - (o["x"], o["y"])) @ left)
            if o["hit"]:
                outcome = "hit"
            elif not wheels[t].any():
                outcome = "off_road"
            else:
                outcome = "left" if d_obs > 0 else "right"
        else:
            d_obs, outcome = float("nan"), "not_reached"
        obstacle_rows.append({"seed": ep["seed"], "obstacle": k, "track_idx": o["track_idx"],
                              "outcome": outcome, "d_obs": d_obs})

    offroad = wheels.sum(axis=1) == 0
    clear = ~zone
    straight = ep["straight"][i] & clear
    outcomes = [r["outcome"] for r in obstacle_rows]
    row = {
        "seed": ep["seed"],
        "end_reason": ep["end_reason"],
        "steps": T,
        "tiles_frac": ep["tiles_visited"] / n,
        "wheels_on_road": float(wheels.sum(axis=1).mean()),
        "center_dev": float(np.abs(d[clear]).mean() / TRACK_WIDTH) if clear.any() else float("nan"),
        "jerk": float(np.abs(np.diff(steer)).mean()) if T > 1 else 0.0,
        "straight_steer": float(np.abs(steer[straight]).mean()) if straight.any() else float("nan"),
        "first_offroad_step": int(np.argmax(offroad)) if offroad.any() else T,
        "left_road": bool(offroad.any()),
        "reached": sum(o != "not_reached" for o in outcomes),
        "hits": outcomes.count("hit"),
        "left": outcomes.count("left"),
        "right": outcomes.count("right"),
        "off_road": outcomes.count("off_road"),
    }
    return row, obstacle_rows


def mean_ci(values):
    """Mean of per-episode values with a 95% t interval: mean +- t * std / sqrt(n)."""
    v = np.array([x for x in values if not math.isnan(x)], dtype=float)
    n = len(v)
    mean = float(v.mean()) if n else float("nan")
    half = T95[max(k for k in T95 if k <= n - 1)] * v.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    return {"mean": mean, "low": mean - half, "high": mean + half, "n": n}


def proportion_ci(k, n, z=1.96):
    """k successes out of n, with a 95% Wilson interval.

    Unlike p +- z * sqrt(p(1-p)/n), it doesn't collapse to zero width at 0/n or n/n (a policy that
    hit 0 of 50 boxes could still have a true hit rate of a few percent) and stays inside [0, 1].
    """
    if n == 0:
        return {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "n": 0}
    p = k / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return {"mean": p, "low": center - half, "high": center + half, "n": n}


def summarize(rows):
    """Per-episode metrics: mean over episodes. Obstacle metrics: pooled over all obstacles."""
    summary = {name: mean_ci([r[name] for r in rows]) for name in PER_EPISODE}
    # Episodes that never left the road count as their length: the mean is then a lower bound.
    summary["first_offroad_step"]["never_left"] = sum(not r["left_road"] for r in rows)
    summary["hit_rate"] = proportion_ci(sum(r["hits"] for r in rows), sum(r["reached"] for r in rows))
    summary["left_frac"] = proportion_ci(sum(r["left"] for r in rows), sum(r["left"] + r["right"] for r in rows))
    return {name: summary[name] for name in METRICS}


# ---- writing a run ----

def git_info():
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_run(run_dir, episodes, info):
    """Compute the metrics of the episodes and write run.json, episodes.csv and obstacles.csv."""
    rows, obstacle_rows = [], []
    for ep in episodes:
        row, obs_rows = episode_metrics(ep)
        rows.append(row)
        obstacle_rows += obs_rows
    steer = np.concatenate([ep["steer"] for ep in episodes])
    run = {
        "name": run_dir.name,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        **info,
        "code": git_info(),
        "metrics": summarize(rows),
        "end_reasons": {r: sum(row["end_reason"] == r for row in rows) for r in {row["end_reason"] for row in rows}},
        "steer_hist": {"edges": STEER_BINS.tolist(), "counts": np.histogram(steer, STEER_BINS)[0].tolist()},
    }
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    write_csv(run_dir / "episodes.csv", rows)
    write_csv(run_dir / "obstacles.csv", obstacle_rows)
    return run


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- report ----

def load_runs(names, split):
    """run.json of the named runs (folder names in evals/ or paths), or of every run, oldest first.

    Model runs are kept only if they were evaluated on the given split: different splits are
    different tracks. Human runs (demo tracks) are kept as the baseline for either split.
    """
    dirs = [Path(n) if Path(n).is_dir() else EVALS_DIR / n for n in names] or [
        d for d in EVALS_DIR.iterdir() if (d / "run.json").exists()
    ]
    runs = []
    for d in dirs:
        run = json.loads((Path(d) / "run.json").read_text())
        if run["policy"]["kind"] != "human" and run["eval"].get("split") != split:
            print(f"skipping {run['name']}: split {run['eval'].get('split')}, not {split}")
            continue
        with open(Path(d) / "obstacles.csv") as f:
            run["d_obs"] = [float(r["d_obs"]) for r in csv.DictReader(f) if r["outcome"] != "not_reached"]
        runs.append(run)
    return sorted(runs, key=lambda r: r["created"])


DIGITS = {"jerk": 4, "straight_steer": 3, "first_offroad_step": 0}  # default 2


def fmt(m, name):
    if math.isnan(m["mean"]):
        return "-"
    digits = DIGITS.get(name, 2)
    text = f"{m['mean']:.{digits}f} [{m['low']:.{digits}f},{m['high']:.{digits}f}]"
    if name == "first_offroad_step":
        text += f" ({m['never_left']}/{m['n']} never)"
    return text


def print_table(runs):
    header = ["run", "N"] + METRICS + ["note"]
    table = [header] + [
        [r["name"], str(r["metrics"]["tiles_frac"]["n"])] + [fmt(r["metrics"][m], m) for m in METRICS]
        + [r.get("note") or ""] for r in runs
    ]
    widths = [max(len(row[c]) for row in table) for c in range(len(header))]
    for row in table:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)))
    print("mean [95% CI]; first_offroad_step counts never-left episodes as their length (a lower bound)")
    print("hit_rate n = obstacles reached; left_frac n = clean passes:",
          ", ".join(f"{r['name']} {r['metrics']['hit_rate']['n']}/{r['metrics']['left_frac']['n']}" for r in runs))


TEXT, GRID, HUMAN = "#3d3d3a", "#d9d8d2", "#6b6a65"  # neutral ink; the human baseline is neutral gray
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]  # categorical, fixed order


def plot_report(runs, path):
    import matplotlib
    matplotlib.use("Agg")  # files only, no window
    import matplotlib.pyplot as plt

    human = next((r for r in runs if r["policy"]["kind"] == "human"), None)
    models = [r for r in runs if r["policy"]["kind"] != "human"]
    fig = plt.figure(figsize=(17, 11), layout="constrained")
    grid = fig.add_gridspec(3, 4)

    def tidy(ax, title):
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=TEXT, labelsize=8)

    # One panel per metric: each model run (oldest first) with its 95% CI, the human as a band.
    for k, name in enumerate(METRICS):
        ax = fig.add_subplot(grid[k // 4, k % 4])
        if human:
            m = human["metrics"][name]
            ax.axhspan(m["low"], m["high"], color=HUMAN, alpha=0.15, lw=0)
            ax.axhline(m["mean"], color=HUMAN, ls="--", lw=1.5)
            ax.annotate("human", (1, m["mean"]), xycoords=("axes fraction", "data"), xytext=(-4, 3),
                        textcoords="offset points", ha="right", fontsize=8, color=TEXT)
        x = np.arange(len(models))
        ms = [r["metrics"][name] for r in models]
        means = np.array([m["mean"] for m in ms])
        err = [means - [m["low"] for m in ms], [m["high"] for m in ms] - means]
        ax.errorbar(x, means, yerr=err, fmt="o", color=SERIES[0], ms=7, lw=2, capsize=3)
        ax.set_xticks(x, [r["name"] for r in models], rotation=30, ha="right")
        ax.set_xlim(-0.5, max(len(models), 1) - 0.5)
        tidy(ax, name)

    # Distributions: one series per run, the human in gray, models in the fixed categorical order.
    colors = [HUMAN if r is human else SERIES[models.index(r) % len(SERIES)] for r in runs]
    ax = fig.add_subplot(grid[2, :2])
    ax.axvspan(-HIT_BAND, HIT_BAND, color=GRID, alpha=0.5, lw=0)
    ax.text(0, 1, "≈ hits", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=TEXT)
    for side in (-1, 1):
        ax.axvline(side * TRACK_WIDTH, color=HUMAN, lw=1, ls=":")
    bins = np.linspace(-9, 9, 37)
    for r, c in zip(runs, colors):
        ax.hist(np.clip(r["d_obs"], -9, 9), bins, density=True, histtype="step", lw=2, color=c,
                label=f"{r['name']} (n={len(r['d_obs'])})")
    ax.set_xlabel("d_obs: offset from the box when alongside it (+ = left; dotted = road edges)", color=TEXT)
    ax.legend(fontsize=8, frameon=False)
    tidy(ax, "pass offsets (all reached obstacles)")

    ax = fig.add_subplot(grid[2, 2:])
    for r, c in zip(runs, colors):
        counts = np.array(r["steer_hist"]["counts"], dtype=float)
        ax.stairs(counts / counts.sum(), r["steer_hist"]["edges"], lw=2, color=c, label=r["name"])
    ax.set_xlabel("steering (-1 = full left)", color=TEXT)
    ax.set_ylabel("fraction of steps", color=TEXT)
    ax.legend(fontsize=8, frameon=False)
    tidy(ax, "steering distribution")

    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("rollout", help="evaluate a model on the seeds of a split")
    p.add_argument("checkpoint", help="checkpoint name: models/checkpoints/<name>.pth (from models.train)")
    p.add_argument("--split", choices=list(SPLITS), default="dev")
    p.add_argument("--episodes", type=int, help="only the first N seeds of the split (e.g. 10: quick check)")
    p.add_argument("--name", help="run folder name (default: the checkpoint name, + -test / -<N>ep)")
    p.add_argument("--note", default="", help='what changed, e.g. "added dropout"')
    p.add_argument("--max-episode-steps", type=int, default=2000)
    p.add_argument("--no-clip", action="store_true", help="skip the dashboard's seed-0 GIF (~10 s)")
    p.add_argument("--horizon", type=int, default=None,
                   help="action-chunking models: actions executed per predicted chunk "
                        "(default: the model's HORIZON); a run name gets -h<N> when given")
    p = sub.add_parser("human", help="metrics of the human demos (the baseline)")
    p.add_argument("data", nargs="?", default="data/plain")
    p.add_argument("--name", default="human")
    p.add_argument("--note", default="")
    p = sub.add_parser("report", help="table + evals/report.png")
    p.add_argument("runs", nargs="*", help="run names in evals/ (default: all)")
    p.add_argument("--split", choices=list(SPLITS), default="dev", help="compare model runs of this split")
    p.add_argument("--out", default=str(EVALS_DIR / "report.png"))
    args = parser.parse_args()

    if args.command == "rollout":
        seeds = list(SPLITS[args.split])[: args.episodes]
        name = args.name or (args.checkpoint + ("-test" if args.split == "test" else "")
                             + (f"-{args.episodes}ep" if args.episodes else "")
                             + (f"-h{args.horizon}" if args.horizon is not None else ""))
        run_dir = EVALS_DIR / name
        if run_dir.exists():
            parser.error(f"{run_dir} already exists: pick another --name")
        device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"
        model, checkpoint, sidecar = load_checkpoint(args.checkpoint, device)
        try:
            actor = Actor(model, device, args.horizon)
        except ValueError as e:
            parser.error(str(e))
        env = SpeedControl(gym.make("CarRacingObstacles-v0", max_episode_steps=args.max_episode_steps))
        episodes = []
        for seed in seeds:
            episodes.append(drive(env, seed, actor.steer_fn))
            print(f"seed {seed}: {episodes[-1]['end_reason']}, {len(episodes[-1]['steer'])} steps")
        info = {
            "note": args.note,
            "policy": {
                "kind": "model",
                "model": sidecar["model"],
                "parameters": sum(p.numel() for p in model.parameters()),
                "summary": str(model),
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": sha256(checkpoint),
                "checkpoint_modified": datetime.datetime.fromtimestamp(checkpoint.stat().st_mtime).isoformat(timespec="seconds"),
            },
            "training": sidecar,
            # horizon: actions executed per predicted chunk (None: a single-action model)
            "eval": {"split": args.split, "seeds": seeds, **env_config(env), "sampling_seed": None,
                     "horizon": actor.horizon if actor.model_horizon else None},
        }
        env.close()
    elif args.command == "human":
        run_dir = EVALS_DIR / args.name
        if run_dir.exists():
            parser.error(f"{run_dir} already exists: pick another --name (or delete it to redo)")
        episodes, configs = [], set()
        for path in episode_files(args.data):
            ep, meta = replay_demo(path)
            episodes.append(ep)
            configs.add(json.dumps({k: meta[k] for k in ("env_id", "target_speed", "k", "num_obstacles",
                                                          "obstacle_size", "max_episode_steps")}))
            print(f"{path.name} (seed {meta['seed']}): {ep['end_reason']}, {len(ep['steer'])} steps")
        assert len(configs) == 1, f"demos recorded with different env settings: {configs}"
        info = {
            "note": args.note,
            "policy": {"kind": "human", "data": args.data, "episodes": len(episodes)},
            "training": None,
            "eval": {"seeds": [ep["seed"] for ep in episodes], **json.loads(configs.pop())},
        }
    else:
        runs = load_runs(args.runs, args.split)
        print_table(runs)
        plot_report(runs, args.out)
        print(f"saved {args.out}")
        raise SystemExit

    run = save_run(run_dir, episodes, info)
    if args.command == "rollout" and not args.no_clip:
        from dashboard.record import GIF_NAME, record_gif  # the dashboard's 10 s clip of seed 0
        record_gif(model, device, run_dir / GIF_NAME, horizon=args.horizon)
    print_table([run])
    print(f"saved {run_dir}")
