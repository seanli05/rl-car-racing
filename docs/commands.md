# Command cheat sheet

Run everything from the repo root. Either `source .venv/bin/activate` once per terminal and use
`python`, or prefix every command with `.venv/bin/python` (shown below).

## The usual loop

```bash
.venv/bin/python -m il.teleop --record data/plain                  # 1. record demos
.venv/bin/python -m models.train models.cnn:CNN --name cnn-v2      # 2. train -> models/checkpoints/cnn-v2.pth + .json
.venv/bin/python -m model_testing.watch cnn-v2                     # 3. look at it drive
.venv/bin/python -m model_testing.evaluate rollout cnn-v2 --note "what changed"   # 4. evaluate on the dev seeds (~8 min)
.venv/bin/python -m model_testing.evaluate report                  # 5. compare with earlier runs
.venv/bin/python -m dashboard.serve                                # 6. or browse every run: http://localhost:8000
```

Then add a dated entry to `notes/log.md`.

Evaluate right after training: a `.pth` only loads into the class that made it, so once that class
changes, the checkpoint can't be evaluated again.

## Recording demos (`il/teleop.py`)

```bash
.venv/bin/python -m il.teleop                          # test-drive, nothing saved
.venv/bin/python -m il.teleop --record data/plain      # save each episode to data/plain/ep_NNNN.npz
.venv/bin/python -m il.teleop --record data/plain --fps 25   # slower game = more reaction time
.venv/bin/python -m il.teleop --view obs               # see the 96x96 frame the policy sees
```

- The trackpad steers, the speed controller handles gas.
- **Enter** restarts (the episode is saved). **Esc** quits and *discards* the episode in progress.
- Every track gets a fresh random seed >= 1000. Seeds 0-999 are reserved for evaluation.

## Watching

```bash
.venv/bin/python -m il.replay data/plain/ep_0000.npz              # a recorded demo, re-simulated
.venv/bin/python -m il.replay data/plain/ep_0000.npz --view obs --fps 10   # the saved frames, slowed down

.venv/bin/python -m model_testing.watch firsttest                  # models/checkpoints/firsttest.pth, live
.venv/bin/python -m model_testing.watch firsttest --seed 5 --fps 25 --view obs
```

`watch` keys: **Space** pauses, **Enter** skips to the next track, **Esc** quits. `--seed` picks the
first evaluation track (0-999), so you can watch exactly the track where an eval run went wrong.

## Training (`models/train.py`)

```bash
.venv/bin/python -m models.train models.cnn:CNN --name cnn-v2                       # defaults: 7 epochs, lr 1e-3
.venv/bin/python -m models.train models.cnn:CNN --name cnn-v2 --epochs 10 --lr 3e-4 --batch-size 64
.venv/bin/python -m models.train models.cnn:CNN --name cnn-v2 --seed 1             # same config, other init
.venv/bin/python -m models.train models.cnn:CNN --name cnn-v2-n30 --train-episodes 30  # fixed training-set size
.venv/bin/python -m models.train models.cnn:CNN --name cnn-v2-final --all-data     # no held-out demos
```

- The held-out set is always the first 12 demos, `ep_0000`-`ep_0011` (`TEST_EPISODES` in
  `models/dataset.py`), so test losses compare across runs even as you record more demos. Training
  takes the next `--train-episodes N` (default: all the rest). The sidecar lists both sets' files.

- Writes `models/checkpoints/<name>.pth` (weights) and `<name>.json` (the sidecar: every setting,
  the optimizer, the model module's first docstring sentence, per-epoch train/test loss). `evaluate` copies the sidecar into its run.
  Checkpoints are git-ignored; `--name` must be new.
- Model files (`models/cnn.py`, ...) only define classes. Each class needs a
  `loss(self, images, labels)` method returning the batch-mean loss as a scalar tensor.
- Choose settings with the held-out loss, then train the model
  you log with `--all-data`. Before trusting a small difference between configs, train 2-3
  `--seed`s of each.

## Evaluating (`model_testing/evaluate.py`)

```bash
# a checkpoint on the dev split, seeds 0-49 (the default; ~8 min) -> evals/cnn-v2/
.venv/bin/python -m model_testing.evaluate rollout cnn-v2 --note "added dropout"

# quick check: the first 10 dev seeds (~1.5 min; wide confidence intervals) -> evals/cnn-v2-10ep/
.venv/bin/python -m model_testing.evaluate rollout cnn-v2 --episodes 10

# the test split, seeds 500-599: only for final claims, not after every change -> evals/cnn-v2-test/
.venv/bin/python -m model_testing.evaluate rollout cnn-v2 --split test

# human baseline (re-run after recording more demos; delete evals/human first, ~7 min)
.venv/bin/python -m model_testing.evaluate human data/plain

# compare runs: table + evals/report.png
.venv/bin/python -m model_testing.evaluate report                  # every dev run + the human baseline
.venv/bin/python -m model_testing.evaluate report human cnn-v2 cnn-v3   # only these
.venv/bin/python -m model_testing.evaluate report --split test
```

- Each run is `evals/<name>/`: `run.json` (metadata + summary metrics), `episodes.csv` and
  `obstacles.csv`. It's committed, so the history is kept in git.
- `rollout <name>` loads `models/checkpoints/<name>.pth` (the class comes from its `.json`) and saves
  to `evals/<name>/`. The run folder must be new: delete or rename it to redo a run, or pass
  `--name` to save under another name.
- `rollout` also records `evals/<name>/seed0.gif` (the first 10 s of seed 0, ~10 s extra) for the
  dashboard; `--no-clip` skips it.
- Episodes are one lap. End reasons: `lap_finished` (back at the start with > 95% of tiles),
  `lap_incomplete` (back at the start with <= 95%), `off_playfield`, `stalled` (no progress for
  10 s), `time_limit` (safety net).

## Dashboard (`dashboard/`)

```bash
.venv/bin/python -m dashboard.serve                 # http://localhost:8000 (--port to change)
.venv/bin/python -m dashboard.serve --no-backfill   # don't record missing clips on start
.venv/bin/python -m dashboard.record firsttest      # record a run's seed-0 clip by hand
```

- Reads `evals/` on every page load, and re-checks every 15 s and when the tab regains focus:
  a finished rollout shows up without restarting anything.
- Per run: the seed-0 clip, the architecture as a layer diagram (parsed from `run.json`'s model
  summary, so old runs keep working after the class changes), training settings + loss curve, the
  training data size (frames/episodes, tracked across iterations on Progress), and every metric
  against the previous iteration and the human baseline.
- On start it records clips for runs that have none, but only if `models/checkpoints/<name>.pth` is
  still the checkpoint that run evaluated (same sha256).

## Tests

```bash
.venv/bin/python -m pytest tests/                         # everything (~45 s)
.venv/bin/python -m pytest tests/test_evaluate.py -q      # one file
.venv/bin/python -m pytest tests/ -k pass_side            # tests whose name matches
```

## Env and speed controller (less often)

```bash
.venv/bin/python -m il.obstacles                          # keyboard driving with gas/brake, obstacles env
.venv/bin/python -m il.speed_control --target-speed 35    # arrow-key steering, controller handles gas
.venv/bin/python -m il.tune_speed_control sweep           # re-run the k sweep (~8 min)
.venv/bin/python -m il.tune_speed_control plot            # redraw its plots from the saved logs
```

## Git

```bash
git status
git add -p && git commit -m "message"      # review each change before committing it
```

`data/`, `runs/` and `videos/` are git-ignored, so demos are **not** backed up by git. Back up
`data/` yourself.
