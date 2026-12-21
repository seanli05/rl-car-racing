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
.venv/bin/python -m model_testing.watch mog-v1 --dist              # + the predicted steering distribution
```

Action-chunking models (`HORIZON = H` in the class, e.g. `models/mog_action_chunking.py`) predict
H actions at once. `--horizon N` (on `watch`, `evaluate rollout`, `dagger drive`, `dagger mine`)
executes the first N of each chunk, then predicts again; default: the model's H, the whole chunk.
`evaluate rollout` adds `-h<N>` to the run name when it's given and records it in `run.json`
(`eval.horizon`). Single-action models only accept `--horizon 1`.

`--dist` (off by default, mixture models only: `models/mog.py`) adds a panel under the steering bar,
on the same x-axis: each Gaussian component as weight x density in its own color, their sum (the full
mixture) in white, and a yellow line at the steering `predict()` picks. The numbers are each
component's pi / mu / sigma. Pause (Space) before an obstacle to read them. For action-chunking models the panel plots each
component's predicted steering trajectory over the chunk instead (x = steps ahead, up = left), with a
+-sigma band, bolder for larger pi; the shaded steps are the ones executed (`--horizon`), and the white
line is the rest of the chunk the car is executing now.

`watch` keys: **Space** pauses, **Enter** skips to the next track, **Esc** quits. `--seed` picks the
first evaluation track (0-999), so you can watch exactly the track where an eval run went wrong.

## HG-DAgger (`model_testing/dagger.py`)

```bash
.venv/bin/python -m model_testing.dagger drive cnn-v1-15ep                         # practice, nothing saved
.venv/bin/python -m model_testing.dagger drive cnn-v1-15ep --record data/dagger/r1 # round 1
.venv/bin/python -m model_testing.dagger drive cnn-v1-15ep --seed 1234           # that track first, then 1235, ...
.venv/bin/python -m model_testing.dagger stats data/dagger/r1 data/dagger/r2       # takeovers per round
.venv/bin/python -m model_testing.dagger mine cnn-v1-15ep --seeds 100              # find failing training seeds (~17 min)

# retrain on the plain demos + every round so far (only your frames from the DAgger episodes)
.venv/bin/python -m models.train models.cnn:CNN --name cnn-v1-15ep-d1 --train-episodes 15 --extra-data data/dagger/r1
.venv/bin/python -m models.train models.cnn:CNN --name cnn-v1-15ep-d1-skip6 --train-episodes 15 \
    --extra-data data/dagger/r1 --skip-after-takeover 9     # drop each takeover's first 9 frames (~0.25 s)
```

- The policy drives on fresh training seeds (>= 1000). **Tab** takes over / hands back (the bar turns
  orange; the blue tick is the policy's steering), **Space** pauses, **Enter** ends the episode
  early, **Esc** quits.
- With `--record`, every episode with at least one takeover is saved automatically when it ends,
  Enter included. Esc discards only the episode in progress. An episode the policy drove alone has
  nothing to train on: it's not saved, just logged to `<DIR>/no_takeover.jsonl` so `stats` still
  counts it in the takeover rate.
- Episodes end like evaluate's: one lap, or `stalled` after 10 s without progress (`--stall-steps 0`
  turns that off, e.g. to practise grass recoveries). `--fps` defaults to 35, the same as teleop.
- One folder per round, `data/dagger/r<N>`, recorded with the newest checkpoint. Not in `data/plain`:
  `--extra-data` only adds to training, so the held-out demos stay the same.
- `mine` runs the checkpoint headlessly on `--seeds` random training seeds (~10 s each) and prints
  every seed that doesn't end `lap_finished`, with its end reason; Ctrl-C stops and prints what's
  done. Drive each with `drive NAME --seed S --record ...` (then Esc on the next seed). Mine with
  the checkpoint you'll drive. Mined rounds have far higher takeover rates than random ones, so
  compare `stats` only between rounds of the same kind.
- Take over early (first sign of drift toward the road edge), hand back once stable (~1-2 s).
  Only for drift, not to avoid obstacles. The plan and reasoning:
  `docs/dagger-plan.md`.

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
- `--extra-data DIR` (repeatable) adds HG-DAgger folders to training, human-steered frames only;
  see the HG-DAgger section.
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

## Chunking check (`model_testing/chunk_check.py`)

Offline, no training: is a chunk of the next H steering values (or of the lateral displacement)
bimodal left/right at obstacle decision frames (rel -40..-20 before the box)? Fits a 2-component
diagonal MoG per target and horizon, and prints how well its components line up with the pass side.

```bash
.venv/bin/python -m model_testing.chunk_check                       # all demos in data/plain -> table + evals/chunk_check.png (~6 min)
.venv/bin/python -m model_testing.chunk_check --cache /tmp/cc.npz   # replay once, rerun in seconds
.venv/bin/python -m model_testing.chunk_check --episodes 51         # only the first 51 demos (evals/human's set)
.venv/bin/python -m model_testing.chunk_check --horizons 20 40 60 --rel -40 -20 --out evals/cc.png
```

- `align` = unsupervised component vs side (0.5 = none, 1 = perfect); `lda` = the labeled upper
  bound (episode-split CV). The mixture is unconditional over pooled tracks: a conservative proxy
  for the image-conditioned head.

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
