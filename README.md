# rl-car-racing

Learning imitation learning on Gymnasium's `CarRacing-v3`: record human demonstrations,
train behavioral cloning policies (MSE CNN, then Gaussian, mixture of Gaussians,
discretized/autoregressive, and flow-matching heads), and study compounding errors with HG-DAgger.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install swig            # needed first: Box2D builds against it
pip install -r requirements.txt
```

## Run

Drive the car yourself with the built-in demo (arrow keys to steer/gas/brake):

```bash
python -m gymnasium.envs.box2d.car_racing
```

Test-drive with steering only (left/right arrows; the speed controller handles gas):

```bash
python -m il.speed_control --target-speed 35
```

Drive with the trackpad (a virtual steering wheel; Enter restarts, Esc quits) and record
demonstrations, one `.npz` per episode:

```bash
python -m il.teleop                                # test-drive, nothing saved
python -m il.teleop --record data/plain            # saves data/plain/ep_0000.npz, ep_0001.npz, ...
python -m il.teleop --sensitivity 0.008 --centering 0.05 --fps 20   # tune the feel / game speed
python -m il.teleop --view obs                     # show the 96x96 frame the policy sees
```

With `--record`, every episode is saved when it ends (lap finished, off the map, time limit, or
Enter to restart), including partial ones; Esc quits and discards the episode in progress. Each
uses a fresh random seed >= 1000 (0-999 are reserved for evaluation). The metadata records the seed, env config,
teleop settings and why the episode ended; `il.episodes.load_episode(path)` returns
`(arrays, meta)`.

Watch a recorded episode (Esc stops):

```bash
python -m il.replay data/plain/ep_0000.npz                 # re-simulated from seed + actions, full view
python -m il.replay data/plain/ep_0000.npz --view obs      # the saved 96x96 frames the policy trains on
python -m il.replay data/plain/ep_0000.npz --fps 10        # slower (default: the recorded fps)
```

The full view re-drives the episode in a fresh env built from its metadata and checks every frame
against the saved obs; it stops with an error if they differ (i.e. the env code changed since
recording). `--view obs` needs no simulation, so it always works.

Run the tests:

```bash
python -m pytest tests/
```

## Speed controller (steering-only actions)

To study multimodal demonstrations (passing an obstacle on the left vs the right), the action is
reduced to steering alone. `il/speed_control.py` is a Gymnasium wrapper that works on both
`CarRacing-v3` and `CarRacingObstacles-v0` featuring a proportional controller that automatically sets the gas every step, reducing our policy dimensionality just to 1 (steering).

```
gas = clip(k * (target_speed - speed), 0, 1),   brake = 0
```

- **Defaults:** `target_speed = 35`, chosen by test-driving as the fastest speed that still handles
  hairpins and obstacles. `k = 0.04`, chosen from the sweep below.


### Choosing k

`il/tune_speed_control.py` sweeps 10 values of k over 5 seeds at target 35. Each run is a full
1000-step episode with the same centerline-following steering rule.

![Controller metrics vs k at target 35](docs/speed_control_metrics.png)

- **Larger k only adds overshoot.** It keeps the gas floored longer, and the stored wheelspin keeps
  pushing after the gas is cut. With no drag or brake, the extra speed persists until turns bleed
  it off: +6.6% at k = 0.05, +20% at 0.1, and +31% at 1.
- **k = 0.04 is the edge.** It matches the fastest rise, overshoots by almost 0%, and spends 98% of
  the time within ±2% of target after settling, the best of every k tested. Smaller k never overshoots but rises more slowly (50–160 steps).

To reproduce:

```bash
python -m il.tune_speed_control sweep               # ~8 min; logs every step to runs/tune_speed_control/
python -m il.tune_speed_control plot                # redraws metrics.csv and plots/ from the logs
python -m il.tune_speed_control replay --k 0.1 --seed 3   # MP4 in videos/; --render-mode human for a window
```

Full measurements and reasoning are in `notes/log.md` (2026-10-15 and 2026-10-16).

## Evaluating a policy

`model_testing/evaluate.py` drives a policy headlessly and records 8 metrics in
`evals/<run name>/` (committed: a few KB per run). The human demos go through the same code,
re-simulated from their seeds and saved steering, so the baseline is directly comparable.

```bash
python -m models.train models.cnn:CNN --name cnn-v2       # -> models/checkpoints/cnn-v2.pth + .json
python -m model_testing.evaluate rollout cnn-v2 --note "what changed"    # models/checkpoints/cnn-v2.pth -> evals/cnn-v2/
python -m model_testing.evaluate rollout cnn-v2 --episodes 10             # quick check -> evals/cnn-v2-10ep/
python -m model_testing.evaluate human data/plain        # the human baseline -> evals/human/
python -m model_testing.evaluate report                  # table of dev runs + evals/report.png
python -m dashboard.serve                                 # interactive dashboard of every run: http://localhost:8000
```

Every model is evaluated on the same tracks: the `dev` split (seeds 0-49, the default) after every
training run, and the `test` split (seeds 500-599, `--split test`) only for final claims, so the
models never get tuned to it. Demos are recorded on seeds >= 1000, so no evaluation track is ever
a training track. Each episode is one lap: it ends when the car is back at the start (in order),
as `lap_finished` with > 95% of tiles and `lap_incomplete` otherwise, so a car never gets a second
lap to pick up the tiles it missed. (evaluate applies the 95% rule itself: the env, by itself,
only finishes a lap at 100%.) A car making no progress for 10 s ends as `stalled`.

Metrics: `tiles_frac`, `wheels_on_road` (0-4), `hit_rate` (hits / obstacles reached),
`center_dev` (mean |offset| / road half-width, outside obstacle zones), `jerk` (mean |change in
steering|), `straight_steer` (mean |steering| on clear straights), `first_offroad_step` (first
step with no wheel on the road) and `left_frac` (left / clean passes). Exact definitions are in the
module docstring. Each run's `run.json` also records the model summary, checkpoint hash, git
commit, a training sidecar (`<checkpoint>.json`, written by `models/train.py`) and a `--note`.
A state_dict only loads into its class, so evaluate right after training. With N = 10 the 95%
intervals are wide; use `--episodes 50` for results worth logging.

## Layout

- `il/` — project code (`obstacles.py`, `speed_control.py`, `tune_speed_control.py`,
  `episodes.py`, `teleop.py`, `replay.py`)
- `models/` — policy classes, the training dataset and `train.py` (checkpoints go to the
  git-ignored `models/checkpoints/`); `model_testing/` — watch and evaluate them, and
  collect HG-DAgger corrections (`dagger.py`)
- `evals/` — evaluation runs (metrics + metadata + a seed-0 clip)
- `dashboard/` — local web dashboard over `evals/` (`python -m dashboard.serve`)
- `tests/` — pytest tests
- `docs/` — figures used in this README, and `commands.md`: a cheat sheet of every command
- `notes/log.md` — lab notebook
- `data/`, `runs/`, `videos/` — demonstrations, training runs, recordings (git-ignored)
