"""The dashboard's clip of a policy: the first 10 s of evaluation seed 0, as evals/<run>/seed0.gif.

model_testing/evaluate.py's rollout calls record_gif() right after evaluating, with the model it
evaluated, so the clip always shows the evaluated weights. backfill() records clips for runs that
have none (e.g. evaluated before this existed), but only if the checkpoint on disk is still the one
the run evaluated (same sha256): checkpoints get retrained under the same name.

  .venv/bin/python -m dashboard.record          # backfill every run without a clip
  .venv/bin/python -m dashboard.record firsttest
"""

import argparse
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw

from dashboard.data import EVALS_DIR, GIF_NAME
from il.episodes import end_reason
from il.speed_control import SpeedControl
from model_testing.watch import Actor, load_policy

SEED = 0
SECONDS = 10
ENV_FPS = 50  # the env's own frame rate: 50 steps = 1 s
FRAME_EVERY = 2  # 25 fps GIF: smooth enough, half the size
SIZE = (360, 240)  # the 600x400 render, scaled down
BAR_H = 14


def frame_with_bar(rgb, steer):
    img = Image.fromarray(rgb).resize(SIZE, Image.BILINEAR)
    out = Image.new("RGB", (SIZE[0], SIZE[1] + BAR_H), (24, 24, 27))
    out.paste(img, (0, 0))
    d = ImageDraw.Draw(out)
    cx, y0, y1, half = SIZE[0] // 2, SIZE[1] + 4, SIZE[1] + BAR_H - 4, SIZE[0] // 2 - 12
    d.rectangle((cx - half, y0, cx + half, y1), fill=(55, 55, 60))
    fill = int(steer * half)
    d.rectangle((min(cx, cx + fill), y0, max(cx, cx + fill), y1), fill=(42, 120, 214))
    d.line((cx, y0 - 2, cx, y1 + 2), fill=(200, 200, 200))
    return out


def record_gif(model, device, path, seed=SEED, seconds=SECONDS, horizon=None):
    """Drive seed `seed` for `seconds` and save the clip (steering bar below). Returns the path.
    horizon: actions executed per chunk for action-chunking models (watch.Actor; default the model's)."""
    env = SpeedControl(gym.make("CarRacingObstacles-v0", render_mode="rgb_array"))
    actor = Actor(model, device, horizon)
    obs, _ = env.reset(seed=seed)
    frames, steer = [], 0.0
    for t in range(seconds * ENV_FPS):
        if t % FRAME_EVERY == 0:
            frames.append(frame_with_bar(env.render(), steer))
        action = actor(obs)
        steer = float(action[0])
        obs, _, terminated, truncated, info = env.step(action)
        if end_reason(terminated, truncated, info) is not None:
            break
    env.close()
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")  # the server never sees half a file
    frames[0].save(tmp, format="GIF", save_all=True, append_images=frames[1:],
                   duration=1000 * FRAME_EVERY // ENV_FPS, loop=0, optimize=True)
    tmp.replace(path)
    return path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def backfill(names=None, evals_dir=EVALS_DIR, log=print):
    """Record seed0.gif for model runs without one whose checkpoint still matches. Returns paths."""
    device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"
    done = []
    for d in sorted(Path(evals_dir).iterdir()):
        if names and d.name not in names:
            continue
        if not (d / "run.json").exists() or (d / GIF_NAME).exists():
            continue
        policy = json.loads((d / "run.json").read_text())["policy"]
        if policy["kind"] != "model":
            continue
        checkpoint = Path(policy["checkpoint"])
        if not checkpoint.exists():
            log(f"clip {d.name}: skipped, {checkpoint} is gone")
            continue
        if sha256(checkpoint) != policy.get("checkpoint_sha256"):
            log(f"clip {d.name}: skipped, {checkpoint} was changed after this run (sha256 differs)")
            continue
        try:
            model = load_policy(policy["model"], checkpoint, device)
        except Exception as e:  # the class changed since: the weights no longer fit it
            log(f"clip {d.name}: skipped, can't load {checkpoint} into {policy['model']}: {e}")
            continue
        log(f"clip {d.name}: recording seed {SEED}...")
        done.append(record_gif(model, device, d / GIF_NAME))
        log(f"clip {d.name}: saved {d / GIF_NAME}")
    return done


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*", help="run names in evals/ (default: every run without a clip)")
    args = parser.parse_args()
    backfill(args.runs)
