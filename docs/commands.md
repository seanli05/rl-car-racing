# Command cheat sheet

Run everything from the repo root. Either `source .venv/bin/activate` once per terminal and use
`python`, or prefix every command with `.venv/bin/python` (shown below).

## The usual loop

```bash
.venv/bin/python -m il.teleop --record data/plain                  # 1. record demos
.venv/bin/python -m models.firsttest                               # 2. train -> firsttest.pth + firsttest.json
.venv/bin/python -m model_testing.watch models.firsttest:CNN firsttest.pth          # 3. look at it drive
.venv/bin/python -m model_testing.evaluate rollout models.firsttest:CNN firsttest.pth \
    --name <run-name> --note "what changed"                        # 4. evaluate on the dev seeds (~8 min)
.venv/bin/python -m model_testing.evaluate report                  # 5. compare with earlier runs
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

.venv/bin/python -m model_testing.watch models.firsttest:CNN firsttest.pth             # a model, live
.venv/bin/python -m model_testing.watch models.firsttest:CNN firsttest.pth --seed 5 --fps 25 --view obs
```

`watch` keys: **Space** pauses, **Enter** skips to the next track, **Esc** quits. `--seed` picks the
first evaluation track (0-999), so you can watch exactly the track where an eval run went wrong.

## Training

```bash
.venv/bin/python -m models.firsttest
```

It writes `firsttest.pth` (the weights) and `firsttest.json` (the training sidecar: data, epochs,
lr, losses) in the repo root. Copying the script to a new model file? Change its output names and
its `"model"` field, or it overwrites and mislabels `firsttest`'s.

## Evaluating (`model_testing/evaluate.py`)

```bash
# a model on the dev split, seeds 0-49 (the default; ~8 min)
.venv/bin/python -m model_testing.evaluate rollout models.firsttest:CNN firsttest.pth --name cnn-v2 --note "added dropout"

# quick check: the first 10 dev seeds (~1.5 min; wide confidence intervals)
.venv/bin/python -m model_testing.evaluate rollout models.firsttest:CNN firsttest.pth --episodes 10 --name cnn-v2-quick

# the test split, seeds 500-599: only for final claims, not after every change
.venv/bin/python -m model_testing.evaluate rollout models.firsttest:CNN firsttest.pth --split test --name cnn-final-test

# human baseline (re-run after recording more demos; delete evals/human first, ~7 min)
.venv/bin/python -m model_testing.evaluate human data/plain

# compare runs: table + evals/report.png
.venv/bin/python -m model_testing.evaluate report                  # every dev run + the human baseline
.venv/bin/python -m model_testing.evaluate report human cnn-v2 cnn-v3   # only these
.venv/bin/python -m model_testing.evaluate report --split test
```

- Each run is `evals/<name>/`: `run.json` (metadata + summary metrics), `episodes.csv` and
  `obstacles.csv`. It's committed, so the history is kept in git.
- `--name` must be new: delete or rename an old run folder to redo it.
- Episodes are one lap. End reasons: `lap_finished`, `lap_incomplete` (back at the start with
  < 95% of tiles), `off_playfield`, `stalled` (no progress for 10 s), `time_limit` (safety net).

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
