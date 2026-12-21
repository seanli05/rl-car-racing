"""HG-DAgger: watch a policy drive, take over when it drifts, and record the corrections.

The policy steers, as in watch.py. When it starts to drift, press Tab: you steer with the trackpad
(il/teleop.py's virtual wheel) until the car is back on a normal line, then Tab again to hand back.
Every frame is saved with an "expert" mask (True where you steered) and the policy's own output
(il/episodes.py), and training keeps only your frames (models/dataset.py: training_frames). So the
data is labels for the states the policy actually reaches, which plain demos never show.

Tracks are fresh random training seeds (>= FIRST_TRAIN_SEED), like teleop: never the evaluation
seeds, or the model would be tuned to the dev split. Episodes end by evaluate.py's rules (one lap
at the start line, stalled after 10 s without progress) or the env's (off the playfield, time limit).

Keys: Tab takes over / hands back, Space pauses (pause, then Tab, to catch a drift early),
Enter ends the episode early, Esc quits. With --record every episode that ends with at least one
takeover is saved automatically, Enter included; Esc discards only the episode in progress. An
episode the policy drove alone has no training frames, so it isn't saved: it's one line in
<DATASET_DIR>/no_takeover.jsonl instead, so stats still counts its steps.

  .venv/bin/python -m model_testing.dagger drive cnn-v1-15ep                         # practice, nothing saved
  .venv/bin/python -m model_testing.dagger drive cnn-v1-15ep --record data/dagger/r1
  .venv/bin/python -m model_testing.dagger drive cnn-v1-15ep --seed 1234     # this track, then 1235, ...
  .venv/bin/python -m model_testing.dagger stats data/dagger/r1 data/dagger/r2       # intervention summary
  .venv/bin/python -m model_testing.dagger mine cnn-v1-15ep --seeds 100              # find failing tracks

mine runs the policy headlessly on --seeds random training seeds and prints every seed that doesn't
end lap_finished, with its end reason. Drive those with `drive NAME --seed S`: the policy is
deterministic on a track, so it should fail there again (mine with the same checkpoint, on the
same machine). A round of mined seeds has a much higher takeover rate than a random one, so
compare stats only between rounds of the same kind; to track progress, compare mine's failure
count for each checkpoint at the same --seeds.

How to intervene: take over at the first clear sign of drift, not once the car is already on the
grass; also take some deliberate grass recoveries. Hand back once the car is stable (~1-2 s).
Don't correct things the policy handles fine. Take over for drift toward the edge of the road only,
not to avoid obstacles: obstacle avoidance is left to the policy head (a later experiment), so this
data changes one thing. If an obstacle swerve sends the car toward the grass, that is drift: take
over then.
"""

import argparse
import datetime
import json
import re
import time
from collections import Counter
from pathlib import Path

import gymnasium as gym
import numpy as np
import pygame
import torch

from il.episodes import car_state, end_reason, load_episode, make_step, save_episode
from il.speed_control import TARGET_SPEED, SpeedControl
from il.teleop import BAR_H, FIRST_TRAIN_SEED, FPS, VIEW_H, VIEW_W, TrackpadSteering, draw, grab_mouse
from model_testing.evaluate import STALL_STEPS, Progress, sha256
from model_testing.evaluate import drive as run_episode  # headless; drive() below is the interactive loop
from model_testing.watch import Actor, load_checkpoint
from models.dataset import episode_files

POLICY_COLOR = (0, 200, 0)  # steering bar while the policy drives
HUMAN_COLOR = (255, 150, 0)  # ... and while you do (the policy's steering is then a blue tick)
KEYS = "Tab take over/hand back, Space pause, Enter next track, Esc quit"
NO_TAKEOVER_LOG = "no_takeover.jsonl"  # in a dataset folder: episodes the policy drove alone


def take_over(wheel, steer):
    """Start a takeover: the wheel picks up the steering the car has now, so there's no jump to 0."""
    wheel.value = float(steer)


def dagger_step(env, obs, policy_action, human, wheel, dx):
    """One frame: whoever is driving chooses the steering, the env steps, the step is recorded.

    dx is this frame's trackpad motion; it only moves the wheel while the human drives. Returns
    (next_obs, step, terminated, truncated, info); step is make_step's record plus "expert" and
    "policy_action" (il/episodes.py). As there, the car state is read before the step.
    """
    policy_action = np.asarray(policy_action, dtype=np.float32).reshape(1)
    action = np.array([wheel.update(dx)], dtype=np.float32) if human else policy_action
    state = car_state(env)
    next_obs, reward, terminated, truncated, info = env.step(action)
    step = make_step(obs, action, state, reward, info)
    step["expert"] = bool(human)
    step["policy_action"] = policy_action
    return next_obs, step, terminated, truncated, info


def log_no_takeover(folder, **entry):
    """Append one episode without takeovers to folder/NO_TAKEOVER_LOG (no frames are saved)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    entry["timestamp"] = datetime.datetime.now().isoformat(timespec="seconds")
    with open(folder / NO_TAKEOVER_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")


def no_takeover_episodes(folder):
    """The entries log_no_takeover wrote to folder, oldest first ([] if none)."""
    path = Path(folder) / NO_TAKEOVER_LOG
    return [json.loads(line) for line in path.read_text().splitlines() if line] if path.exists() else []


def round_of(folder):
    """data/dagger/r3 -> 3; None if the folder isn't named r<N>."""
    m = re.fullmatch(r"r(\d+)", Path(folder).name)
    return int(m.group(1)) if m else None


def drive(args):
    device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"
    model, checkpoint, _ = load_checkpoint(args.name, device)
    try:
        actor = Actor(model, device, args.horizon)
    except ValueError as e:
        raise SystemExit(f"--horizon: {e}")
    policy_sha256 = sha256(checkpoint)
    env = SpeedControl(
        gym.make(
            "CarRacingObstacles-v0", render_mode="rgb_array", max_episode_steps=args.max_episode_steps
        ),
        target_speed=args.target_speed,
    )
    pygame.init()
    screen = pygame.display.set_mode((VIEW_W, VIEW_H + BAR_H))
    grab_mouse()
    clock = pygame.time.Clock()
    wheel = TrackpadSteering(args.sensitivity, args.centering)
    rng = np.random.default_rng()  # unseeded on purpose: a fresh track every episode
    quit, next_seed = False, args.seed
    while not quit:
        if next_seed is None:
            seed = int(rng.integers(FIRST_TRAIN_SEED, 2**31))
        else:  # --seed: that track first, then count up
            seed, next_seed = next_seed, next_seed + 1
        obs, info = env.reset(seed=seed)
        actor.reset()
        progress = Progress(env, args.stall_steps)
        wheel.reset()
        pygame.mouse.get_rel()  # discard motion from between episodes
        steps, reason, human, paused, takeovers = [], None, False, False, 0
        steer = policy_steer = 0.0
        terminated = truncated = False
        pygame.display.set_caption(f"dagger {args.name}, seed {seed}: {KEYS}")
        while reason is None:
            frame = env.render() if args.view == "full" else obs
            draw(screen, frame, steer, HUMAN_COLOR if human else POLICY_COLOR,
                 marker=policy_steer if human else None)
            clock.tick(args.fps)
            toggle = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    reason = "user_quit"
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_RETURN:
                    reason = "user_reset"
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_TAB:
                    toggle = not toggle  # two presses in one frame cancel out
            # Read the motion every frame, so motion while the policy drives (or while paused) is
            # thrown away instead of piling up for the next takeover.
            dx = pygame.mouse.get_rel()[0]
            if reason is not None:
                break
            if toggle:
                human = not human
                if human:
                    take_over(wheel, steer)
                    takeovers += 1
                who = "YOU steer" if human else "policy steers"
                pygame.display.set_caption(
                    f"dagger {args.name}, seed {seed}: {who}, {takeovers} takeovers | {KEYS}"
                )
            if paused:
                continue
            if human:
                # While you steer, the policy's action (the marker, and the saved policy_action) is a
                # fresh prediction each frame, so when you hand back it starts a new chunk from here.
                actor.reset()
            policy_a = actor(obs)
            obs, step, terminated, truncated, info = dagger_step(env, obs, policy_a, human, wheel, dx)
            steps.append(step)
            steer, policy_steer = float(step["action"][0]), float(policy_a[0])
            reason = end_reason(terminated, truncated, info) or progress.update()
        quit = reason == "user_quit"
        n_human = sum(s["expert"] for s in steps)
        print(f"seed {seed}: {reason}, {len(steps)} steps, {takeovers} takeovers, "
              f"{n_human} human frames ({n_human / max(len(steps), 1):.0%})")
        if args.record and quit:
            print("  not saved (Esc discards the episode in progress)")
        elif args.record and steps and n_human == 0:
            log_no_takeover(args.record, seed=seed, steps=len(steps), end_reason=reason,
                            policy=args.name, policy_sha256=policy_sha256, round=round_of(args.record))
            print(f"  not saved (no takeover); counted in {Path(args.record) / NO_TAKEOVER_LOG}")
        elif args.record and steps:
            path = save_episode(
                args.record, steps, env, seed, reason, terminated, truncated,
                reason == "lap_finished", source="dagger", policy=args.name,
                policy_sha256=policy_sha256, round=round_of(args.record), takeovers=takeovers,
                fps=args.fps, sensitivity=args.sensitivity, centering=args.centering,
                view=args.view, stall_steps=args.stall_steps,
            )
            print(f"  saved {path}")
    env.close()
    pygame.quit()


# ---- mine ----

def random_training_seeds(n, rng):
    """n distinct random seeds >= FIRST_TRAIN_SEED (never evaluation seeds)."""
    seeds = []
    while len(seeds) < n:
        seed = int(rng.integers(FIRST_TRAIN_SEED, 2**31))
        if seed not in seeds:
            seeds.append(seed)
    return seeds


def mine_seeds(env, seeds, steer_fn):
    """Drive each seed headlessly with steer_fn(obs, t); yield (seed, end_reason) as each finishes.

    Same rules as drive(): the env's ends plus Progress's lap/stall rules (evaluate.drive).
    """
    for seed in seeds:
        yield seed, run_episode(env, seed, steer_fn)["end_reason"]


def mine(args):
    """Print every mined seed that doesn't end lap_finished; Ctrl-C prints what's done so far."""
    device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"
    model, _, _ = load_checkpoint(args.name, device)
    try:
        actor = Actor(model, device, args.horizon)
    except ValueError as e:
        raise SystemExit(f"--horizon: {e}")
    # dagger drive's env with its default settings, without rendering: the same track and dynamics
    env = SpeedControl(gym.make("CarRacingObstacles-v0", max_episode_steps=2000), target_speed=TARGET_SPEED)
    seeds = random_training_seeds(args.seeds, np.random.default_rng())
    print(f"mining {args.name} on {args.seeds} training seeds ({device}; ~10 s each, "
          f"~{max(args.seeds * 10 / 60, 1):.0f} min). Ctrl-C stops and prints what's done.")
    failures, done, start = [], 0, time.time()
    width = len(str(args.seeds))
    try:
        for seed, reason in mine_seeds(env, seeds, actor.steer_fn):
            done += 1
            if reason != "lap_finished":
                failures.append((seed, reason))
                print(f"[{done:>{width}}/{args.seeds}] seed {seed:>10}  {reason}")
    except KeyboardInterrupt:
        print("\nstopped early")
    env.close()
    counts = Counter(reason for _, reason in failures)
    print(f"\ndone: {done} seeds in {(time.time() - start) / 60:.1f} min, {len(failures)} not lap_finished"
          + (f" ({', '.join(f'{n} {r}' for r, n in counts.most_common())})" if failures else ""))
    if failures:
        print(f"{'seed':<12}end_reason")
        for seed, reason in failures:
            print(f"{seed:<12}{reason}")
    return failures


# ---- stats ----

def episode_stats(arrays):
    """Intervention numbers for one HG-DAgger episode's arrays (needs "expert" and "policy_action")."""
    expert = arrays["expert"].astype(bool)
    starts = np.flatnonzero(expert & ~np.r_[False, expert[:-1]])  # one per takeover
    gap = np.abs(arrays["policy_action"][:, 0] - arrays["action"][:, 0])
    return {
        "steps": len(expert),
        "takeovers": len(starts),
        "human": int(expert.sum()),
        # how far the policy's steering was from yours on the frames you drove
        "disagreement": float(gap[expert].mean()) if expert.any() else float("nan"),
    }


def stats(folders):
    """Print per-episode and per-folder intervention summaries.

    The rate is takeovers per 1,000 policy-driven steps: how often the policy needs help. It should
    fall from round to round as the policy improves. Episodes the policy drove alone (not saved,
    see NO_TAKEOVER_LOG) count too: leaving them out would overstate the rate.
    """
    for folder in folders:
        files, clean = episode_files(folder), no_takeover_episodes(folder)
        rows, reasons, policies = [], Counter(), Counter()
        print(f"\n{folder}")
        if not files and not clean:
            print("  no episodes in this folder")
            continue
        print(f"  {'episode':<10}{'policy':<16}{'end':<16}{'steps':>6}{'takeovers':>10}"
              f"{'human':>7}{'|policy-you|':>14}")
        for path in files:
            arrays, meta = load_episode(path)
            if "expert" not in arrays:
                print(f"  {path.stem:<10}not an HG-DAgger episode, skipped")
                continue
            r = episode_stats(arrays)
            rows.append(r)
            reasons[meta["end_reason"]] += 1
            policies[meta.get("policy", "?")] += 1
            print(f"  {path.stem:<10}{meta.get('policy', '?'):<16}{meta['end_reason']:<16}{r['steps']:>6}"
                  f"{r['takeovers']:>10}{r['human']:>7}{r['disagreement']:>14.3f}")
        for e in clean:
            rows.append({"steps": e["steps"], "takeovers": 0, "human": 0})
            reasons[e["end_reason"]] += 1
            policies[e["policy"]] += 1
            print(f"  {'(none)':<10}{e['policy']:<16}{e['end_reason']:<16}{e['steps']:>6}{0:>10}{0:>7}{'-':>14}")
        if not rows:
            print("  no HG-DAgger episodes")
            continue
        steps = sum(r["steps"] for r in rows)
        takeovers = sum(r["takeovers"] for r in rows)
        human = sum(r["human"] for r in rows)
        policy_steps = steps - human
        print(f"  {len(rows)} episodes ({len(clean)} without takeovers, not saved), {steps:,} steps, "
              f"policy: {dict(policies)}")
        print(f"  takeovers: {takeovers}, {1000 * takeovers / max(policy_steps, 1):.1f} per 1,000 policy steps")
        print(f"  human frames: {human:,} ({human / steps:.1%}), "
              f"{human / max(takeovers, 1):.0f} per takeover")
        print(f"  end reasons: {dict(reasons)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HG-DAgger: take over a policy and record corrections")
    sub = parser.add_subparsers(dest="command", required=True)
    d = sub.add_parser("drive", help="watch a checkpoint drive, take over with Tab")
    d.add_argument("name", help="checkpoint name: models/checkpoints/<name>.pth")
    d.add_argument("--record", metavar="DATASET_DIR", help="save episodes here, e.g. data/dagger/r1")
    d.add_argument("--fps", type=int, default=FPS,
                   help="game speed, default the same as teleop's so all data has one reaction time")
    d.add_argument("--sensitivity", type=float, default=0.005, help="wheel units per pixel")
    d.add_argument("--centering", type=float, default=0.07, help="per-frame decay toward 0 (0 = off)")
    d.add_argument("--target-speed", type=float, default=TARGET_SPEED)
    d.add_argument("--max-episode-steps", type=int, default=2000)
    d.add_argument("--stall-steps", type=int, default=STALL_STEPS,
                   help="end as stalled after this many steps without progress (0 = never)")
    d.add_argument("--view", choices=["full", "obs"], default="full", help="obs: what the policy sees")
    d.add_argument("--seed", type=int, default=None,
                   help=f"first track (>= {FIRST_TRAIN_SEED}), then count up; default: a random one each time")
    d.add_argument("--horizon", type=int, default=None,
                   help="action-chunking models: actions executed per chunk (default: the model's HORIZON)")
    s = sub.add_parser("stats", help="intervention summary of recorded HG-DAgger folders")
    s.add_argument("folders", nargs="+")
    m = sub.add_parser("mine", help="run a checkpoint headlessly on training seeds, print the failures")
    m.add_argument("name", help="checkpoint name: models/checkpoints/<name>.pth (the one you'll drive with)")
    m.add_argument("--seeds", type=int, required=True, help="how many random training seeds to simulate")
    m.add_argument("--horizon", type=int, default=None,
                   help="action-chunking models: actions executed per chunk (default: the model's HORIZON)")
    args = parser.parse_args()
    if args.command == "mine" and args.seeds < 1:
        parser.error("--seeds must be at least 1")
    if args.command == "drive" and args.seed is not None and args.seed < FIRST_TRAIN_SEED:
        parser.error(f"--seed {args.seed} is an evaluation seed (0-{FIRST_TRAIN_SEED - 1}): recording "
                     f"corrections there would tune the model to the eval tracks. Use >= {FIRST_TRAIN_SEED}.")
    if args.command == "drive":
        drive(args)
    elif args.command == "mine":
        mine(args)
    else:
        stats(args.folders)
