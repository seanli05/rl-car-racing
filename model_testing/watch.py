"""Watch a trained policy drive, live, in a pygame window.

Same env and window as il/teleop.py (SpeedControl(CarRacingObstacles-v0)), but the model steers
instead of the trackpad; the bar below the game shows its steering. Each step: preprocess obs_t the
same way training did (models/dataset.py: preprocess), run the model, clip to [-1, 1], step.

Tracks come from the evaluation seeds (0-999), which teleop never records on, so you're watching
the policy on tracks it has never seen. Episodes start at --seed and count up. A summary line is
printed after each one.

Keys: Space pauses, Enter skips to the next track, Esc quits.

  .venv/bin/python -m model_testing.watch firsttest
  .venv/bin/python -m model_testing.watch firsttest --seed 5 --fps 25 --view obs
  .venv/bin/python -m model_testing.watch mog-v1 --dist      # + the predicted distribution, per frame

--dist (off by default; mixture models only, e.g. models/mog.py) adds a panel under the bar with
the model's steering distribution for the frame on screen: model_testing/mixture_panel.py.

The name is a checkpoint saved by models/train.py: it loads models/checkpoints/<name>.pth, and reads
the model class from <name>.json (the sidecar), so you don't have to type it.
"""

import argparse
import json

import gymnasium as gym
import numpy as np
import pygame
import torch

from il.episodes import end_reason
from il.speed_control import TARGET_SPEED, SpeedControl
from il.teleop import BAR_H, FIRST_TRAIN_SEED, VIEW_H, VIEW_W, draw
from models.dataset import preprocess
from models.train import CHECKPOINTS_DIR, make_model
from model_testing.mixture_panel import PANEL_H, MixturePanel, mixture_of


def load_policy(spec, checkpoint, device):
    """Build the model class named by "module:Class" and load its weights (a state_dict file).

    A state_dict holds only the weights, not the architecture, so we need the class to rebuild the
    network before loading into it. Model files only define classes (training is models/train.py),
    so importing one is cheap.
    """
    model = make_model(spec)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    return model.to(device).eval()  # eval(): dropout/batchnorm switch to inference behavior


def load_checkpoint(name, device):
    """models/checkpoints/<name>.pth, with the class and training settings from <name>.json.

    Returns (model, checkpoint path, sidecar dict).
    """
    checkpoint = CHECKPOINTS_DIR / f"{name}.pth"
    if not checkpoint.exists():
        names = sorted(p.stem for p in CHECKPOINTS_DIR.glob("*.pth"))
        raise SystemExit(f"no {checkpoint}; available: {', '.join(names) or 'none'}")
    sidecar = json.loads(checkpoint.with_suffix(".json").read_text())
    return load_policy(sidecar["model"], checkpoint, device), checkpoint, sidecar


@torch.no_grad()  # inference only: don't build the graph for backprop
def act(model, obs, device):
    x = preprocess(obs).unsqueeze(0).to(device)  # (1, 3, 96, 96): a batch of one frame
    # Models whose forward() outputs distribution parameters (e.g. models/mog.py) turn them into
    # one steering value in predict(); MSE models' forward() already is the steering.
    out = model.predict(x) if hasattr(model, "predict") else model(x)
    steer = float(np.clip(out.item(), -1.0, 1.0))  # outputs are unbounded; the env isn't
    return np.array([steer], dtype=np.float32)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="checkpoint name: models/checkpoints/<name>.pth")
    parser.add_argument("--seed", type=int, default=0, help=f"first evaluation seed (0-{FIRST_TRAIN_SEED - 1})")
    parser.add_argument("--fps", type=int, default=50, help="50 = real time; lower to watch closely")
    parser.add_argument("--target-speed", type=float, default=TARGET_SPEED)
    parser.add_argument("--max-episode-steps", type=int, default=2000)
    parser.add_argument("--view", choices=["full", "obs"], default="full", help="obs: what the policy sees")
    parser.add_argument("--dist", action="store_true",
                        help="mixture models: show the predicted steering distribution each frame")
    args = parser.parse_args()
    if not 0 <= args.seed < FIRST_TRAIN_SEED:
        parser.error(f"--seed must be an evaluation seed, 0-{FIRST_TRAIN_SEED - 1}")

    device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"
    model, _, sidecar = load_checkpoint(args.name, device)
    if args.dist and not hasattr(model, "mixture"):
        parser.error(f"--dist needs a model with a mixture() method; {args.name} is {sidecar['model']}")
    panel = MixturePanel() if args.dist else None
    env = SpeedControl(
        gym.make(
            "CarRacingObstacles-v0", render_mode="rgb_array", max_episode_steps=args.max_episode_steps
        ),
        target_speed=args.target_speed,
    )
    pygame.init()
    screen = pygame.display.set_mode((VIEW_W, VIEW_H + BAR_H + (PANEL_H if panel else 0)))
    pygame.display.set_caption(f"watch {args.name}: Space pauses, Enter next track, Esc quits")
    clock = pygame.time.Clock()

    seed, quit = args.seed, False
    while not quit:
        obs, info = env.reset(seed=seed)
        steer, steps, paused, reason = 0.0, 0, False, None
        dist = mixture_of(model, obs, device) if panel else None  # for the obs on screen
        while reason is None:
            draw(screen, env.render() if args.view == "full" else obs, steer, flip=panel is None)
            if panel:
                panel.draw(screen, *dist)
                pygame.display.flip()
            clock.tick(args.fps)
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    reason = "user_quit"
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_RETURN:
                    reason = "user_reset"
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    paused = not paused
            if reason is not None or paused:
                continue
            action = act(model, obs, device)
            steer = float(action[0])
            obs, reward, terminated, truncated, info = env.step(action)
            if panel:
                dist = mixture_of(model, obs, device)
            steps += 1
            reason = end_reason(terminated, truncated, info)
        quit = reason == "user_quit"
        u = env.unwrapped
        print(
            f"seed {seed}: {reason}, {steps} steps, tiles {u.tile_visited_count}/{len(u.track)}, "
            f"obstacle hits {info.get('obstacle_hits', 0)}"
        )
        seed += 1
    env.close()
    pygame.quit()
