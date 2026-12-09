# Plan: HG-DAgger for trajectory drift

Status: implemented 2026-12-07 (sections 1-4, 6); round 1 (section 5) not run yet.
Usage is in `docs/commands.md` (HG-DAgger section). Differences from the draft: the recorder is
`dagger drive NAME` (subcommands, like evaluate), and `--stall-steps 0` answers the last open
question.

## Why

`cnn-v1-15ep` (15 plain demos, 21,251 frames) finished 42/50 dev laps; the other 8 were 6 `stalled`
and 2 `off_playfield`. Both are compounding error: the policy drifts into states the demos never
show (the demos are a good driver who stays on the road), and it has no labels for getting back.
Seed 38 is typical: the car left the track, wandered on the grass for > 10 s, found the track again
by luck, and was ended as `stalled`.

More plain demos don't target this: they add on-road frames, not recovery frames. DAgger collects
labels on the states the *policy* reaches.

## Approach: HG-DAgger (human-gated)

The policy drives. When it starts to drift, the human takes over with a key, steers back to a
normal state, and hands control back. Only the frames the human steered become training labels.

Not classic DAgger (human labels every frame while the policy drives): with a trackpad, the human's
steering has no effect on the car, so there's no feedback and labels get worse. HG-DAgger labels
come from actually driving.

## Decisions

| Decision | Choice | Reason |
|---|---|---|
| Seeds | Fresh random training seeds (`>= FIRST_TRAIN_SEED`), as in teleop | Recording on dev seeds (including the 8 failures) would tune the model to the dev split |
| Takeover trigger | Toggle key (Tab); bar changes color while the human drives | Hold-to-drive is awkward with the trackpad; auto-takeover on motion can't tell when to hand back |
| Handover | On takeover, `wheel.value = policy steer` and discard pending mouse motion | No jerk to 0; first labels aren't a fight with the jump |
| What's saved | The whole episode, plus an `expert` mask and the policy's action on every frame | One episode format; frame filtering is decided at training time |
| Training frames | Only `expert == True` frames from DAgger episodes | Training on the policy's own actions teaches it what it already does |
| Storage | `data/dagger/r<round>/`, separate from `data/plain/` | `split_episodes` holds out by filename position; test loss stays on human demos only |
| Retraining | From scratch on plain + all DAgger rounds so far | DAgger's aggregation; also keeps runs comparable to the plain baselines |

## 1. Recording: `model_testing/dagger.py`

A copy of `watch.py`'s loop with teleop's recording and steering added.

```bash
.venv/bin/python -m model_testing.dagger drive cnn-v1-15ep --record data/dagger/r1
.venv/bin/python -m model_testing.dagger drive cnn-v1-15ep          # practice: nothing saved
.venv/bin/python -m model_testing.dagger stats data/dagger/r1       # intervention summary
```

Arguments: checkpoint name (required), `--record DIR`, `--fps` (default 35, teleop's: every plain demo was recorded at 35, so DAgger labels have the same
reaction time as the demos; less time to react, as when driving for real),
`--sensitivity`, `--centering` (teleop's defaults), `--target-speed`, `--max-episode-steps`,
`--view`.

Keys:
- **Tab**: take over / hand back.
- **Space**: pause. Pausing, then Tab, catches a drift before it's a crash.
- **Enter**: end the episode early and save it (`user_reset`), then start the next track.
- **Esc**: quit, discarding the episode in progress (as in teleop).

Saving: with `--record`, every episode with at least one takeover is saved automatically when it
ends (lap finished or incomplete, stalled, off the playfield, time limit), and the next track
starts. An episode the policy drove alone has no training frames, so only one line goes to
`no_takeover.jsonl` in the folder (seed, steps, end reason, policy): stats needs its steps, or the
takeover rate would be overstated. No key press is
needed. The only way to not save an episode is Esc, which discards the episode in progress and
quits; episodes that already ended are kept.

Display: the existing steering bar, colored by who is steering (e.g. green = policy, orange =
human), with the policy's would-be steering drawn as a thin marker while the human drives, so you
can see when it agrees again and it's safe to hand back. Window title shows the round and the
takeover count.

Loop per frame (order matters, see `il/episodes.py`):

```python
draw(...); clock.tick(args.fps); handle events
if toggled:
    human = not human
    if human:
        wheel.value = steer            # smooth handover
        pygame.mouse.get_rel()         # discard motion from while the policy drove
policy_a = act(model, obs, device)     # every frame, also while the human drives
action = np.array([wheel.read()], np.float32) if human else policy_a
state = car_state(env)
next_obs, reward, terminated, truncated, info = env.step(action)
step = make_step(obs, action, state, reward, info)
step["expert"] = human
step["policy_action"] = policy_a
steps.append(step)
obs = next_obs
```

Notes:
- Call `wheel.read()` only while the human drives, or it consumes motion during policy frames.
- Relative mouse mode on for the whole session (as teleop), so the trackpad is always ready.
- Episode end: the same rules as `evaluate.drive()` (lap at the start line by the progress
  frontier, `stalled` after 500 steps without progress), not only the env's own ends. Otherwise an
  episode where a takeover skipped tiles never finishes the lap (the env only ends at 100% of
  tiles) and keeps driving. Do this by moving the frontier/stall bookkeeping out of `drive()` into
  a small helper (e.g. `Progress(env).update() -> reason or None`) that both use. `drive()`'s
  behavior and the eval tests must not change.
- Metadata via `save_episode(..., source="dagger", policy=name, policy_sha256=..., round=...,
  fps=..., sensitivity=..., centering=..., view=...)`. Round is read from the folder name or a
  `--round` flag. The sha ties the data to the exact checkpoint that drove.
- After each episode print: seed, end reason, steps, takeovers, expert frames (and %).

### How to intervene (protocol)

- Take over at the first clear sign of drift (heading for the edge, late into a turn), not once
  the car is already on the grass. Earlier interventions give labels for the states just before
  failure, which is where the policy needs them.
- Also take some deliberate grass recoveries: seed 38 shows the policy does reach the grass, and
  "back to the road from the grass" is a state the plain demos never show.
- Drive only until the car is stable and centered (~1-2 s), then hand back. Long human stretches
  are just plain demos, which is not what this data is for.
- Don't intervene on things the policy handles fine, even if you'd steer differently; that adds
  your style, not recoveries.
- Drift only, not obstacles. Take over when the car heads for the edge of the road, never just to
  avoid a box. Obstacle hits come mostly from the MSE head averaging left and right passes into
  "straight at it", which more labels won't fix; a generative head is the planned fix, and keeping
  obstacles out of the DAgger data lets that experiment be measured on its own. If a swerve around
  (or a hit on) a box sends the car toward the grass, that is drift: take over. While you're
  steering, still pass boxes normally rather than driving into them.
- Track `hit_rate` across rounds anyway: fewer excursions could change it, and it shouldn't get
  worse. The generative-head comparison should then train both heads on the same data (plain +
  the same DAgger rounds).

## 2. Episode format

Two new per-step arrays, added to the module docstring of `il/episodes.py`:

```
expert            (T,) bool          True where the human chose action[t]
policy_action     (T, 1) float32     what the policy output from obs[t] (also on expert frames)
```

`save_episode` needs no change (it saves whatever keys the steps have), except casting these two
dtypes like the others. Plain demos have neither key, and every reader must treat "no `expert`"
as "all frames are expert".

## 3. Training

`models/dataset.py`:
- `Episodes` keeps `obs[expert]`, `action[expert]` when the episode has an `expert` array, else all
  frames. An episode with no takeovers contributes 0 frames (it's still kept on disk for the stats).
- Optional `skip_after_takeover=N`: drop the first N expert frames after each takeover (rising edge
  of the mask), for reaction lag. Default 0. Decided by experiment, not at record time.

`models/train.py`:
- `--extra-data DIR`, repeatable: every `.npz` in those folders goes to training, after the plain
  split. `--train-episodes` and the held-out set keep applying to `--data` only, so test loss is
  still measured on `plain/ep_0000-0011`.
- Sidecar additions: `extra_data` (folders), `extra_files`, `extra_episodes`, `extra_frames` (expert
  frames only), `skip_after_takeover`. `train_frames` is the total actually trained on.
- The dashboard's "Training data" already reads `train_frames`; optionally show plain vs DAgger
  frames in its tooltip.

## 4. Stats: `dagger stats DIR`

Per episode and per folder: takeovers, expert frames and % of steps, mean takeover length,
`|policy_action - action|` on expert frames (how much the policy disagreed), and end reasons.
The **intervention rate per round** (takeovers per 1,000 steps) is the DAgger progress signal: it
should fall from round to round as the policy improves.

## 5. Experiment

Round 1:
1. Record ~15 episodes with `cnn-v1-15ep` into `data/dagger/r1`.
2. Train `cnn-v1-15ep-d1`: `--train-episodes 15 --extra-data data/dagger/r1`, all other settings
   as `cnn-v1-15ep` (10 epochs, lr 1e-3, seed 0).
3. `evaluate rollout cnn-v1-15ep-d1` on dev (50 seeds). Watch `stalled` + `off_playfield`
   (8/50 now) and `tiles_frac`.
4. Train 2-3 `--seed`s before trusting a small difference (8 failures out of 50 is a small count).

Controls, so "it improved" doesn't just mean "more data":
- Compare with `cnn-v1-25ep` (10 more plain demos, ~14k more frames) and against equal human
  effort: DAgger rounds give few frames per minute of driving, so also compare by minutes spent.
- Caveat to resolve first: `cnn-v1-63ep` is much worse than 25ep (22 stalled, 5 lap_finished), so
  "more plain data" isn't currently a clean, monotonic control. Find out why before leaning on it.

Later rounds: record with the newest checkpoint into `data/dagger/r2`, train on plain + r1 + r2,
evaluate, repeat while the intervention rate and dev failures keep falling.

## 6. Tests

- `tests/test_dataset.py` (new) or extend `test_train.py`: an episode with a mask loads only expert
  frames; one without loads all; `skip_after_takeover` drops the right frames at each rising edge;
  an all-False episode gives 0 frames without errors.
- `test_train.py`: `--extra-data` adds frames to training only; the held-out files are unchanged;
  sidecar fields are correct.
- `dagger.py`'s loop logic in a function testable without a window (as teleop's
  `TrackpadSteering`): the toggle sets the wheel to the policy's steering, the mask matches who
  steered, `policy_action` is recorded on every frame. Drive it with scripted events under SDL's
  dummy driver.
- The `Progress` refactor: existing `test_evaluate.py` must pass unchanged.

## 7. Order of work

1. `Episodes` mask + tests (small; unblocks everything).
2. `--extra-data` in train.py + sidecar + tests.
3. `Progress` helper out of `evaluate.drive()`; tests still green.
4. `model_testing/dagger.py` recording loop; practice runs without `--record`.
5. `dagger stats`.
6. Docs: `docs/commands.md` section, `notes/log.md` entry.
7. Round 1 as in section 5.

## 8. Failure mining: `dagger mine` (implemented 2026-12-07, without the multi-seed `--seed`)

### Why

Round 1 (cnn-v1-15ep, 36 episodes, ~45 min of driving) found only 4 takeovers: 0.1 per 1,000
policy steps, 328 frames, 1.5% of the training set. The policy rarely fails, so nearly all the
driving time went into watching it succeed. Mining lets the computer find the failing tracks
headlessly; the human then drives only those.

### Command

```bash
.venv/bin/python -m model_testing.dagger mine cnn-v1-15ep --seeds 100
```

- `NAME`: the checkpoint to mine with. It must be the same one you then drive with `dagger drive`,
  or the failures won't be the same.
- `--seeds N` (required): how many training seeds to simulate in total.
- Seeds: N distinct random seeds `>= FIRST_TRAIN_SEED` (unseeded rng, as in teleop), never
  evaluation seeds. A collision with a seed already in `data/` is possible but negligible (2^31
  seeds), so no check.
- Env and rules: exactly `dagger drive`'s defaults (`SpeedControl(CarRacingObstacles-v0)`,
  `max_episode_steps=2000`, `TARGET_SPEED`, the `Progress` lap/stall rules), so a mined failure is
  what you'd see on that track in `dagger drive`. Episodes go through `evaluate.drive()` with the
  policy's `act()`, headless (no `render_mode`, no window, no frame pacing).
- Same device as `dagger drive` (MPS if available). The env is deterministic, but CPU and MPS
  outputs differ slightly, which can change the car's path.

### Output

Printed only, nothing written. Every seed that doesn't end `lap_finished` (`stalled`,
`off_playfield`, `lap_incomplete`, `time_limit`), with its end reason:

```
mining cnn-v1-15ep on 100 training seeds (~10 s each, ~17 min)
[ 12/100] seed 1838204931  stalled
[ 47/100] seed  502918377  off_playfield
...
done: 100 seeds, 9 not lap_finished (6 stalled, 3 off_playfield)
seed        end_reason
1838204931  stalled
502918377   off_playfield
...
```

- Each failure prints when it's found, with a progress counter, so a long run shows it's alive and
  partial results survive.
- **Ctrl-C** stops mining and still prints the summary and table for the seeds finished so far.
- The final table is just `seed  end_reason`, one per line, easy to copy.

### Driving the mined seeds

You drive each mined seed, the whole track:
`dagger drive cnn-v1-15ep --seed <S> --record data/dagger/r<N>`. The episode saves when it ends;
then press Esc to quit the following seed (S+1), which isn't saved. Optional, if that's tedious:
let `--seed` take several values (`--seed S1 S2 S3`), driven in that order, quitting after the
last one.

### Effect on stats

Mined seeds are chosen because the policy fails on them, so a round recorded on them has a much
higher takeover rate than a random round. `dagger stats` numbers from mined rounds are not
comparable to round 1's. The mining output itself (failures per seed mined) is the comparable
progress number: mine each new checkpoint with the same `--seeds N` and compare the counts.

### Implementation

- `mine_seeds(env, seeds, steer_fn)`: a generator yielding `(seed, end_reason)` per seed, so tests
  can pass a scripted steering function instead of a checkpoint.
- `mine(args)`: loads the checkpoint, draws the seeds, prints as above, catches
  `KeyboardInterrupt`.
- A `mine` subparser in `dagger.py` next to `drive` and `stats`.
- Tests: full left lock on 3 seeds -> all `stalled`, all reported; a pursuit (centerline) driver
  -> `lap_finished`, not reported; seeds are distinct and `>= FIRST_TRAIN_SEED`; the summary
  counts match.
- Docs: `docs/commands.md` (HG-DAgger section), `notes/log.md`.

### Cost

About 10 s per seed on this machine (measured: 11.2 s and 10.2 s for cnn-v1-15ep on seeds 1000 and
1001). 100 seeds take about 17 min and should give roughly 8-16 failures (16% of dev episodes fail;
round 1 saw about 8%). Running several episodes in parallel processes would cut this; not
planned unless it's too slow.

## Open questions

- Reaction lag: is `skip_after_takeover` worth it? Compare N = 0 and N ~ 9 (0.25 s at 35 fps)
  in round 1.
- Oversampling: intervention frames will be ~5-10% of the training set. Start without weighting;
  if dev failures don't move, oversample expert DAgger frames.
- Does the 10 s stall cutoff in recording sessions get in the way when you deliberately leave the
  car on the grass to practise recoveries? If so, add a flag to turn it off while recording.
