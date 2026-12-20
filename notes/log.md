# Lab notebook

## 2026-10-14
- Set up repo: venv, gymnasium[box2d], torch, numpy, matplotlib.
- CarRacing-v3: obs is 96x96x3 uint8; action is [steer in [-1,1], gas in [0,1], brake in [0,1]].

## 2026-10-15
- Added il/obstacles.py: CarRacing subclass with obstacles, registered as CarRacingObstacles-v0
  (import il.obstacles first). Tests in tests/test_obstacles.py (`.venv/bin/python -m pytest tests/`).
- Placement: N obstacles (default 5, 2.5-unit squares) on the track centerline, aligned to track
  heading. Skip first 10% of track (camera zoom), split the rest into N segments, pick a random
  "straight" point (heading change <= 0.15 rad over +-5 points) from the middle 70% of each
  segment (min spacing); fall back to the segment's least-curved point so there are always N.
  Seeded via np_random after track generation, so same seed -> same track and obstacles.
- Why centered on straights: passing left vs right is equally valid -> deliberately bimodal demos.
- Collision: Box2D sensors (not solid), no termination, reward unchanged. Each obstacle counts at
  most once/episode. info["obstacle_hit"] (new hit this step), info["obstacle_hits"] (cumulative).
  Per-obstacle records (x, y, track_idx, hit) in env.unwrapped.obstacles.
- Why no termination: terminating only evaluates obstacles before the first hit, and conflates
  off-track and obstacle failures.
- Color: brown (139, 69, 19), since red is already used by the car, kerbs and gyro indicator.
  Caveat: in grayscale it's close to the road's luminance (~84 vs 102), so keep RGB inputs.
- Tracks are 251-350 points; ~50% of points count as straight at the 0.15 rad threshold.
- Added il/speed_control.py: SpeedControl wrapper (not a subclass: changes the action interface,
  not the world; works on CarRacing-v3 and CarRacingObstacles-v0). Action = steering only,
  Box(-1, 1, (1,)). Each step gas = clip(k * (target_speed - speed), 0, 1), brake = 0, where
  speed = norm of hull linearVelocity. info["action"] = applied [steer, gas, brake];
  info["speed"] = speed the controller saw (before the physics step, i.e. matching the obs the
  steering was chosen from). Test-drive: `.venv/bin/python -m il.speed_control --target-speed 50`.
  Tests in tests/test_speed_control.py.
- Choosing k (5 seeds, centerline-following steerer, plots kept out of the repo):
  - Standing start is friction-limited: rear wheels spin, speed rises ~0.875/step regardless of
    gas. So 95% of target takes >= ~target/0.9 steps (53 steps at 50) for any k.
  - Larger k only adds overshoot: gas stays at 1 until close, wheelspin stored in the rear wheels
    keeps pushing after the gas is cut. No drag/brake -> overshoot persists until turns bleed it.
    Target 50: k=0.1 +10%, 0.3 +15%, 1.0 +17%. Target 30: k=0.05 +7%, 0.07 +16%.
  - k=0.04: at the rise floor, ~0% overshoot at targets 30-50, back within ~3% after turns, gas
    mid-turn <= ~0.1 (no rear slides). k=0.01-0.02 too sluggish to replace speed lost in turns.
  - Brake not needed at k=0.04 (left at 0).
- Default target_speed = 50, a starting point only: the simple steerer holds the road at 40-50,
  starts spinning out at 60, and fails badly at 70. Tune by test-driving hairpins and obstacles.

## 2026-10-16
- Settled on target_speed = 35 (test-driving). Added il/tune_speed_control.py to re-run the k sweep
  reproducibly: `sweep` (k x seed grid, pursuit steering, obstacles env, full 1000-step episodes)
  and `replay --k K [--seed S]` (re-drives a logged run, asserting the car state matches the log at
  every step; refuses a k/seed with no finished run). Default saves an MP4 (600x400, 50 fps, ~0.5 MB,
  ~15 s to encode) to videos/tune_speed_control/target35/ via imageio-ffmpeg (added to
  requirements.txt; bundles its own ffmpeg); `--render-mode human` shows the game window instead. One .npz per run in runs/tune_speed_control/target35/ (gitignored):
  applied action, speed, reward, track idx, on-road, hull pose/velocity, per-wheel omega, gas and
  steering angle. Replay works because the env is deterministic (seed + steering), not by
  restoring Box2D state. Plus metrics.csv and plots/ (per-k speed/gas/rear-slip over seeds,
  all-k comparison, metrics vs k, track maps). `plot` redoes metrics.csv and plots/ from the saved
  logs in ~5 s, so changing a metric or plot never needs a sweep rerun.
- Results at 35 (10 ks x 5 seeds): rise floor is 36 steps (full gas from standstill; reached by
  every k >= 0.04). k=0.04: +0.07% overshoot, 0.26% tracking error, 97.6% of time within +-2% of
  target after step 200 (the best; 0.03: 96.8%, 0.01: 82%). k=0.05 already +6.6% overshoot and
  62% in band, 0.1 +20% / 22%, 1.0 +31% / 9%: that overshoot never fully bleeds off in 1000 steps. k=0.01-0.03 slower (50-160 steps) with
  no gain. Why 0.04 is the edge: gas only saturates while error > 1/k = 25, so it starts easing
  off at speed 10 and the rear wheelspin is gone by the time the car reaches 35 (rear slip peaks
  ~27 vs ~33 at k=0.1). Same edge as at targets 30 and 50, so k=0.04 stays the default.

## 2026-10-20
- Added il/episodes.py: one np.savez_compressed .npz per episode, auto-numbered
  (DATASET_DIR/ep_NNNN.npz, opened with "x" so it never overwrites). Every recording loop keeps a
  list of make_step(...) dicts and calls save_episode once. Per-step: obs (T,96,96,3) uint8,
  action (T,1) float32, applied_action (T,3), speed, reward, obstacle_hits, hull position / angle /
  linear and angular velocity. Metadata is a JSON string under "meta" (loads with
  allow_pickle=False): seed, env config read from the env itself (env_id, target_speed, k,
  num_obstacles, obstacle_size, max_episode_steps), end_reason, terminated/truncated/lap_finished,
  steps, timestamp, plus loop-specific extras (teleop: source, fps, sensitivity, centering, view).
- Alignment: index t = the instant action[t] was chosen. obs[t] is the frame it was chosen from;
  car state is read before env.step (same instant as info["speed"]); reward[t] / obstacle_hits[t]
  are what the step produced. The final next_obs isn't saved. Tests: action[t] == f(obs[t]) for a
  pixel-dependent policy f (a mutated loop that appends next_obs fails it), and replaying the saved
  seed + actions through a fresh env built from the metadata reproduces every obs exactly (recorded
  with rgb_array rendering on, replayed headless: rendering doesn't perturb the episode).
- Added il/teleop.py: trackpad as a virtual wheel, value = clip(value * (1 - centering) +
  sensitivity * dx, -1, 1), with dx from pygame.mouse.get_rel and the cursor grabbed + hidden (so
  motion is unbounded). Own pygame window over render_mode="rgb_array" (human mode forces 50 FPS),
  paced by clock.tick(--fps, default 25); physics is always 1/50 s per step. Per frame: draw obs_t,
  tick, read trackpad, step. Steering bar drawn below the game area, never in obs. --view obs shows
  the 96x96 obs upscaled (nearest-neighbor). --max-episode-steps defaults to 2000. Seeds: fresh
  random >= 1000 per episode (0-999 reserved for eval). Every episode saved with --record,
  including user_reset / user_quit ones (empty ones skipped); filter at training time.
- Frame cost (full view): step ~7 ms + render ~8 ms + draw ~1 ms, so 25 fps has plenty of slack.

## 2026-11-12
- Teleop steering got "used up" at the window edge (couldn't turn left at start, or right after a
  long right turn): set_grab + hidden cursor didn't enable SDL relative mode on macOS, so the hidden
  cursor still hit the edge and get_rel returned 0. Now pygame.mouse.set_relative_mode(True)
  (falls back to grab + hide with a warning, e.g. under the headless dummy driver).
- Teleop defaults now --fps 35, --centering 0.07 (chosen by test-driving).
- Esc now discards the episode in progress (not saved), so ending a session doesn't leave a short
  user_quit stub from the track that starts after a finished lap. Enter (user_reset) still saves.
- Added il/replay.py: watch an episode. Default re-simulates (make_env(meta) rebuilds the env from
  the metadata, reset with the saved seed, step the saved actions) and asserts every frame equals
  the saved obs, so it doubles as a check that the env hasn't changed since recording; a one-pixel
  edit to a saved frame is caught at that exact step. --view obs plays the saved frames instead
  (no simulation). Plays at the recorded fps unless --fps. test_episodes' replay test now uses
  make_env, so it covers the function the script relies on.

## 2026-11-22
- Added model_testing/evaluate.py: headless evaluation. `rollout` drives a model on seeds 0..N-1
  (same tracks for every model), `human` re-drives the demos with their saved steering (exact:
  deterministic env; asserts the path matches the saved positions), `report` prints a table and
  draws evals/report.png. Both go through one drive() loop; only the steering source differs.
  Episodes aren't kept: each run is evals/<name>/ (committed) with run.json (model summary =
  str(model) + param count, checkpoint sha256, training sidecar <checkpoint>.json if present, git
  commit + dirty flag, eval config, --note, summary metrics, steering histogram), episodes.csv and
  obstacles.csv. A state_dict only loads into its class, so evaluate right after training.
  firsttest.py now also computes the test loss and writes firsttest.json (the sidecar).
- Metrics (8; d = signed offset from the centerline, + = left; W = 6.67; obstacle zone = 60 units
  before to 10 after a box): tiles_frac; wheels_on_road (mean # wheels touching a tile, the env's
  own test: per-wheel w.tiles); hit_rate (hits / reached, pooled); center_dev (mean |d|/W outside
  zones); jerk (mean |dsteer|); straight_steer (mean |steer| on clear straights, curvature test from
  il/obstacles.py); first_offroad_step (first step with no wheel on a tile; censored at T);
  left_frac (left / clean passes, pooled). Obstacle outcome at the first step the in-order progress
  frontier passes the box: hit (env flag) / off_road (no wheel on road) / left / right by d_obs.
  The frontier only advances 0-10 points per step, so reversing or cutting across the grass isn't
  progress. off_road was added after a CNN run "passed right" at d_obs = -50 from the grass.
- Stats: per-episode metrics mean +- t * std / sqrt(N) (hard-coded t table, no scipy); pooled
  proportions with a Wilson interval (doesn't collapse to 0 width at 0/n: human 4/255 hits ->
  [0.01, 0.04]). The t interval ignores bounds (tiles_frac CI reaches 1.05; first_offroad_step's
  goes negative): a symmetric interval on skewed, bounded data. N = 10 is for quick checks.
- First comparison, firsttest.pth (weights retrained 2026-11-18, no sidecar; N = 10) vs human (all
  51 demos in data/plain):
    metric              firsttest            human
    tiles_frac          0.88 [0.71, 1.05]    1.00
    wheels_on_road      3.26 [2.89, 3.64]    4.00
    hit_rate            0.37 [0.24, 0.52]    0.02 [0.01, 0.04]
    center_dev          0.74 [0.58, 0.89]    0.20 [0.20, 0.21]
    jerk                0.0063               0.0049
    straight_steer      0.064                0.013
    first_offroad_step  146 (0/10 never)     1424 (51/51 never left the road)
    left_frac           0.96 [0.81, 0.99]    0.53 [0.47, 0.59]
  Laps finished 3/10 (6 time limits, 1 off the playfield) vs 51/51.
- Reading it: the CNN leaves the road at steps 46-48 in 8/10 episodes: it steers left (to -0.34)
  during the start zoom-in and drifts off. Overall it drives in the left half (~90% of steps, mean
  d ~ +0.5 W on seeds 0, 3, 4), so left_frac 0.96 is a lane bias, not a per-box choice. Human pass
  offsets are clearly bimodal (humps near +-4.5); the CNN's are a hump near +5 plus a smear across
  the middle (its hits). Steering: same range, but the CNN steers 5x more on clear straights.

## 2026-11-27
- Evaluation seeds split: SPLITS = {"dev": 0-49, "test": 500-599} in model_testing/evaluate.py.
  rollout defaults to all of dev (--episodes N = the first N, e.g. 10 for a quick check); test is
  for final claims only, since checking it after every change tunes the models to its tracks.
  600-999 are an untouched reserve. run.json records the split; report compares one split's model
  runs (default dev) plus the human baseline. Same seeds for every model = paired comparison:
  track difficulty cancels. Fixed eval seeds don't remove training noise (firsttest.py doesn't
  seed torch): train 2-3 seeds per config before trusting a small difference.
- One lap per episode. The env only ends a lap with > 95% of tiles (or all of them); otherwise the
  car keeps driving and collects missed tiles on a second lap. drive() now updates the progress
  frontier live (advance(), shared with the metrics) and ends the episode as lap_incomplete when
  the frontier completes a lap the env didn't count, or stalled after 500 steps without progress.
  time_limit (2000) is only a safety net. Test: a centerline follower with 10 tiles pre-marked
  visited and lap_complete_percent=1.0 stops exactly at the start line. Gotcha: CarRacing also
  finishes the lap when every tile is visited, whatever lap_complete_percent is.
- Effect on firsttest.pth, seeds 0-9 (scratch run, not kept): 8 lap_incomplete, 1 stalled, 1
  off_playfield, 0 time limits (was 6). Seeds 3 and 4, which previously "finished" with 100% of
  tiles, cover 94% in one lap: the env had let them collect the rest after the start line
  (1721 -> 1374 and 1474 -> 1384 steps). tiles_frac 0.88 -> 0.81. evals/firsttest (old rules, no
  split) is skipped by report. The human baseline is unchanged: every demo ends at the env's own
  lap_finished, just before the frontier completes the lap.
- Added models/train.py: one training loop for every model, run as
  `python -m models.train module:Class --name NAME` (the same class spec as watch/evaluate, so the
  sidecar can't mislabel the class, as copying firsttest.py into cnn.py did). Model files now only
  define classes; the training blocks are gone. Each class defines loss(self, images, labels) -> the
  batch-mean loss as a scalar tensor, so heads whose training isn't "output vs label" (Gaussian
  NLL, flow matching: noise + t + a noised action as input) fit the same loop. Adam with --lr,
  --epochs, --batch-size, --test-frac (whole episodes, split seed fixed at 0 so every run holds
  out the same demos), --all-data (final model), --seed (torch: init + shuffling; exact on CPU).
  Per-epoch train and test loss in the sidecar. Saves the last epoch's weights only.
  Writes models/checkpoints/<name>.pth + .json (git-ignored; never overwrites). watch.load_policy
  reuses its make_model. Kept deliberately small (~120 lines): your original training loop, a
  test_loss function, the sidecar. tests/test_train.py: a tiny model with its own loss on 5 short
  episodes: files and sidecar, checkpoint reloads, same seed -> identical weights, --all-data, no
  overwrite.
- models/cnn.py can't run yet: its third conv has no pooling, so the conv stack outputs 24x24x64
  = 36864 features but the first Linear expects 12*12*64 = 9216.

## 2026-11-30: lap_finished at 95%, as intended

- Bug: cnn-v1 and firsttest had lap_incomplete episodes with 96-99.6% of tiles (29 of 31 and 14 of
  15). CarRacing checks its 95% rule (lap_complete_percent) only when tile 0 is visited for the
  first time, and reset() already visits tiles 0 and 1 (the car starts on them). So the env, on
  its own, only finishes a lap at 100% of tiles: every lap_finished so far, human included, was
  exactly 1.0. Our one-lap cutoff then called everything else lap_incomplete.
- Fix: when the progress frontier completes the lap, drive() applies the rule itself:
  lap_finished if tiles_visited / n > lap_complete_percent, else lap_incomplete. New test: ~97% of
  tiles -> lap_finished at 0.95, lap_incomplete at 1.0.
- end_reason only labels the episode; the episode ends at the same step and every metric is the
  same. So the two runs were relabeled from their saved tiles_frac instead of re-run:
  cnn-v1 lap_finished 5 -> 34 (lap_incomplete 31 -> 2, stalled 13, time_limit 1);
  firsttest lap_finished 23 -> 37 (lap_incomplete 15 -> 1, off_playfield 8, stalled 4).
  human unchanged (51 lap_finished, all at 100%).

## 2026-12-07: HG-DAgger tooling

- Why: cnn-v1-15ep failed 8/50 dev episodes (6 stalled, 2 off_playfield), all drift: e.g. seed 38
  left the track, wandered on the grass > 10 s and only found the track again by luck. Plain demos
  never leave the road, so there are no labels for getting back. Plan: docs/dagger-plan.md.
- model_testing/dagger.py: `drive NAME [--record data/dagger/rN]` = watch.py + Tab to take over
  with the trackpad wheel (it starts at the car's current steering, no jump to 0). Fresh training
  seeds, never eval seeds. Episodes save automatically when they end; Esc discards the one in
  progress. `stats DIR...`: takeovers per 1,000 policy steps, human frames, |policy - you|.
- Episode format: + expert (T,) bool and policy_action (T, 1), on every frame. models/dataset.py
  trains only on expert frames (plain demos: all frames); --skip-after-takeover N drops each
  takeover's first N frames (reaction time).
- models/train.py --extra-data DIR (repeatable): training only; held-out set and --train-episodes
  still apply to --data alone. Sidecar: extra_data/episodes/frames/files, skip_after_takeover.
- evaluate.drive()'s lap/stall bookkeeping moved into Progress (shared with dagger.py), no change
  in behavior (test_evaluate unchanged and passing).
- Next: round 1 with cnn-v1-15ep (~15 episodes), train cnn-v1-15ep-d1 (--train-episodes 15
  --extra-data data/dagger/r1), evaluate on dev, compare with cnn-v1-25ep; 2-3 seeds. Also find
  out why cnn-v1-63ep is so much worse than 25ep (22 stalled) before using "more plain data" as
  the control.

## 2026-12-07: DAgger round 1, and failure mining

- Round 1 (cnn-v1-15ep, data/dagger/r1): 36 episodes, 33 without a takeover, only 4 takeovers =
  328 frames (1.5% of training). cnn-v1-15ep-d1 vs cnn-v1-15ep on dev: both 8/50 not finished, on
  almost entirely different seeds (only 19 in both); tiles_frac 0.95 -> 0.92, CIs overlap. Read:
  training-run noise, not a DAgger effect; 1.5% of the data can't move the model. Need seed
  variance (2-3 --seed per model) and far more recovery frames.
- Added `dagger mine NAME --seeds N`: runs the checkpoint headlessly (evaluate.drive, same env and
  rules as dagger drive) on N random training seeds and prints every seed not ending lap_finished
  with its end reason. ~10 s per seed. Then drive each with `dagger drive NAME --seed S --record`.
  Smoke runs on cnn-v1-15ep: seeds 1663956440 and 825821019 stalled (2 of 10 mined).

## 2026-12-08: `watch --dist`, the MoG's predicted distribution live

- models/mog.py: `_split` (output layout + sigma floor, `MIN_SIGMA = 0.01`) shared by loss/predict, and
  `mixture(x) -> (pi, mu, sigma)` for display. Same layers, so mog-v1 checkpoints still load.
- `watch NAME --dist` (off by default; errors for models without `mixture()`): panel under the bar,
  model_testing/mixture_panel.py. teleop.draw got `flip=True` (default unchanged for teleop/replay/dagger).
- First look (3 dev seeds, frames with the car < 20 units from an obstacle): both components sit on top
  of each other. mog-v1: |mu0 - mu1| max 0.125, median 0.026; smaller weight never above 0.25.
  mog-v1-7epochs: max 0.14. So far the trained MoGs are effectively unimodal, not splitting left/right.

## 2026-12-16: chunking check: are action chunks bimodal at obstacles?

- model_testing/chunk_check.py (offline, no training). Decision frames = rel -40..-20 before every
  clean pass; targets per H: next-H steering, lateral displacement d[t+1..t+H] - d[t], and the 1-D
  steering sum. Unsupervised 2-comp diagonal MoG (numpy EM, 10 restarts, relative variance floor);
  `align` = component vs side (0.5 = none); `lda` = labeled upper bound, 5-fold split by episode.
  evaluate.py: the arc-length code moved into `obstacle_rel()` (episode_metrics unchanged, tests pass).
- data/plain now has 75 demos (24 recorded after evals/human): 371 passes (193 L / 178 R), ~10.4k
  frames. `--episodes 51` reproduces evals/human's 134/117. Numbers below: all 75 (first 51 in brackets).

  | H  | reach rel | steer align / lda     | lateral align / lda   | sum align / lda / sign      |
  |----|-----------|-----------------------|-----------------------|-----------------------------|
  | 10 | -23       | 0.62 / 0.71 (0.60/0.70) | 0.62 / 0.69 (0.65/0.70) | 0.52 / 0.69 / 0.69        |
  | 20 | -16       | 0.75 / 0.81 (0.73/0.78) | 0.68 / 0.83 (0.69/0.82) | 0.52 / 0.79 / 0.80 (w 0.03) |
  | 40 | -2        | 0.77 / 0.87 (0.75/0.86) | 0.86 / 0.98 (0.85/0.98) | 0.52 / 0.68 / 0.68        |
  | 60 | +12       | 0.94 / 0.98 (0.94/0.97) | 0.96 / 0.99 (0.96/0.98) | 0.57 / 0.73 / 0.25 (flipped) |

  reach rel = median rel at t+H: H 40 just reaches the box, H 60 goes ~12 units past it.
- Sanity: per-frame steering at decision frames: left -0.030, right -0.004 (std 0.075/0.084);
  background said -0.03 / +0.01. 20-step sum: left -0.87, right +0.44 (51 demos: -0.82 / +0.39),
  vs the earlier -0.86 / +0.65: left matches, right passes come out weaker. Sign agreement 0.80
  (51: 0.77). Not chased down: likely a different frame selection in the earlier quick analysis.
- Read: the sum is a bad target (mixture ~collapses, w_min 0.03 at H 20; at H 60 the steer-back
  flips its sign). Vectors work: from H 40 the mixture splits ~50/50 and finds the side on its own
  (weights 0.47-0.53). Lateral beats steering at H 40 (0.86 vs 0.77; lda 0.98 vs 0.87); at H 60
  both ~0.95. H 60 steps = ~1.7 s at 35 fps, from the decision frame to just past the box.
- Caveat: unconditional mixture over frames pooled from different tracks; the real head sees the
  image (upcoming curves etc.), so this is a conservative proxy. Lateral separating the sides is
  partly by construction (the side is the sign of d at the box), and none of this says the image
  predicts the side at the decision frame: the next step is the chunked head itself.
- Next: chunked MoG with H ~ 40-60. Steering chunks at H 60 are directly executable; lateral needs
  a controller (or use it as an auxiliary target) but separates at H 40 already.

## 2026-12-19: action chunking, training and driving

- models/dataset.py: Episodes_AC (labels (H, 1): a frame's action and the next H - 1). Only frames
  with H training frames ahead, cut per episode; from DAgger episodes only inside >= H-frame human
  stretches (14 DAgger episodes: 194 of 1,135 human frames qualify at H = 60).
- models/train.py reads HORIZON from the model class: Episodes_AC for both training and held-out
  sets, sidecar "horizon" (null for single-action models).
- model_testing/watch.py: Actor replaces per-step act() in watch / evaluate rollout / dagger / the
  dashboard clip. Executes the first --horizon actions of each chunk (default: the model's H), resets
  each episode and, in dagger drive, every frame while the human steers. act() kept as a one-step shortcut.
