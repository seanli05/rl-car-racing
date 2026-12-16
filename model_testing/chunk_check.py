"""Would action chunking make the demos bimodal at obstacles? An offline check, before a chunked MoG head.

  .venv/bin/python -m model_testing.chunk_check                       # -> table + evals/chunk_check.png
  .venv/bin/python -m model_testing.chunk_check --horizons 10 20 40 60 --rel -40 -20
  .venv/bin/python -m model_testing.chunk_check --cache /tmp/x.npz    # replay once (~5 s/demo), reuse after
  .venv/bin/python -m model_testing.chunk_check --episodes 51          # only the first 51 demos (evals/human's set)

Why: a per-frame MoG (models/mog.py) learned one Gaussian at ~0. Where the side of a box is decided,
per-frame steering is unimodal (left and right passes both ~0, std ~0.075); the side only shows up
over time. This asks whether a chunk of the next H steps is bimodal, and how strongly.

Decision frames: every clean pass (evaluate.episode_metrics outcome left/right) in every demo,
re-simulated with evaluate.replay_demo; the frames with rel in [-40, -20] (evaluate.obstacle_rel:
units along the track, < 0 = before the box) before the car reaches the box. The label is the side
it passed on. A frame is skipped if t + H runs past the episode's last step. At ~0.7 units/step,
H = 40 already reaches the box from rel -40 to -20, and H = 60 goes past it.

Targets, per frame t and horizon H:
  steer    a[t .. t+H-1]            the next H steering values (-1 = left)
  lateral  d[t+1 .. t+H] - d[t]     how far the car moves across the road (+ = left;
                                    d from evaluate.centerline at the instant each action is chosen)
  sum      sum of the steer window  1-D baseline (sign agreement: sum < 0 <-> left)

Each target gets a 2-component diagonal-covariance Gaussian mixture (the planned head's form), fit
by numpy EM without labels (several restarts, best log-likelihood, variance floor). Reported:
  align    fraction of frames whose most likely component matches the side, under the better of the
           two component<->side assignments (0.5 = no information, 1 = perfect)
  w        mixture weights: one near 0 = collapsed onto a single component
  lda      held-out accuracy of a shrinkage LDA trained WITH the labels, folds split by episode:
           the upper bound. lda high + align low = the information is there but the unsupervised
           mixture splits along something else.

Caveat: this is an UNCONDITIONAL mixture over frames pooled from different tracks. The real head
sees the image, which explains things like an upcoming curve. So it's a conservative proxy: good
alignment here is strong evidence; weak alignment at large H may only mean unrelated variation
(the next curve) competes with the left/right split.
"""

import argparse
from pathlib import Path

import numpy as np

from model_testing.evaluate import (
    EVALS_DIR, GRID, SERIES, TEXT, centerline, episode_metrics, frontier, obstacle_rel, replay_demo,
)
from models.dataset import episode_files

HORIZONS = [10, 20, 40, 60]
REL_WINDOW = (-40.0, -20.0)
TARGETS = ["steer", "lateral", "sum"]
CAVEAT = ("Caveat: UNCONDITIONAL mixture over frames pooled from different tracks; the real head is "
          "conditioned on the image (upcoming curves etc.). Conservative proxy: good alignment is strong "
          "evidence, weak alignment at large H may just be unrelated variation competing with left/right.")


# ---- data ----

def episode_passes(ep, rel_window=REL_WINDOW):
    """One replayed demo -> (steer (T,), d (T,), rel (T,) per pass, list of passes).

    A pass is a dict: side (0 = left, 1 = right), frames = the steps with rel in rel_window before
    the car reaches the box, and rel = that obstacle's rel for every step.
    """
    track = ep["track"]
    i, u, d = centerline(track, ep["position"])
    _, rows = episode_metrics(ep)
    f = frontier(i + u, len(track))
    passes = []
    for row, o, rel in zip(rows, ep["obstacles"], obstacle_rel(track, i, u, ep["obstacles"])):
        if row["outcome"] not in ("left", "right"):
            continue
        t_reach = int(np.argmax(f >= o["track_idx"]))  # as episode_metrics: first step alongside
        t = np.arange(len(rel))
        frames = t[(rel >= rel_window[0]) & (rel <= rel_window[1]) & (t < t_reach)]
        passes.append({"side": 0 if row["outcome"] == "left" else 1, "frames": frames, "rel": rel})
    return np.asarray(ep["steer"], dtype=float), d, passes


def load_demos(data, rel_window, cache=None):
    """Every demo in data -> list of (steer, d, passes). With cache, replay once and reuse the file."""
    if cache and Path(cache).exists():
        z = np.load(cache, allow_pickle=False)
        if tuple(z["rel_window"]) == tuple(rel_window):
            out = []
            for e in range(int(z["episodes"])):
                passes = [{"side": int(side), "rel": rel, "frames": np.flatnonzero(mask)}
                          for side, rel, mask in zip(z[f"sides_{e}"], z[f"rels_{e}"], z[f"masks_{e}"])]
                out.append((z[f"steer_{e}"], z[f"d_{e}"], passes))
            print(f"loaded {len(out)} demos from {cache}")
            return out
    out = []
    for path in episode_files(data):
        ep, _ = replay_demo(path)
        out.append(episode_passes(ep, rel_window))
        print(f"{path.name}: {len(out[-1][2])} clean passes, {len(ep['steer'])} steps")
    if cache:
        arrays = {"episodes": len(out), "rel_window": np.array(rel_window)}
        for e, (steer, d, passes) in enumerate(out):
            arrays[f"steer_{e}"], arrays[f"d_{e}"] = steer, d
            arrays[f"sides_{e}"] = np.array([p["side"] for p in passes], dtype=int)
            arrays[f"rels_{e}"] = np.array([p["rel"] for p in passes]).reshape(len(passes), len(steer))
            masks = np.zeros((len(passes), len(steer)), dtype=bool)
            for k, p in enumerate(passes):
                masks[k, p["frames"]] = True
            arrays[f"masks_{e}"] = masks
        np.savez_compressed(cache, **arrays)
        print(f"cached {cache}")
    return out


def valid_frames(frames, T, H):
    """The frames whose window still fits in the episode: t + H <= T - 1 (lateral needs d[t+H])."""
    frames = np.asarray(frames, dtype=int)
    return frames[frames + H < T]


def windows(x, frames, H, offset=0):
    """(len(frames), H): x[t+offset .. t+offset+H-1] for each frame t. Never reads past x's end."""
    idx = np.asarray(frames, dtype=int)[:, None] + offset + np.arange(H)[None]
    assert idx.size == 0 or idx.max() < len(x), "window crosses the episode end"
    return x[idx]


def build_targets(demos, H):
    """All decision frames for horizon H -> (targets dict, side (N,), episode (N,), pass id (N,), rel_end (N,))."""
    steer_w, lat_w, side, episode, pass_id, rel_end = [], [], [], [], [], []
    k = 0
    for e, (steer, d, passes) in enumerate(demos):
        for p in passes:
            fr = valid_frames(p["frames"], len(steer), H)
            if len(fr):
                steer_w.append(windows(steer, fr, H))
                lat_w.append(windows(d, fr, H, offset=1) - d[fr][:, None])
                side += [p["side"]] * len(fr)
                episode += [e] * len(fr)
                pass_id += [k] * len(fr)
                rel_end += list(p["rel"][fr + H])
            k += 1
    S, L = np.concatenate(steer_w), np.concatenate(lat_w)
    targets = {"steer": S, "lateral": L, "sum": S.sum(axis=1, keepdims=True)}
    return targets, np.array(side), np.array(episode), np.array(pass_id), np.array(rel_end)


# ---- mixture and classifiers ----

def _log_gauss(X, means, variances):
    """(N, K) log N(x; mean_k, diag(var_k))."""
    diff = X[:, None, :] - means[None]
    return -0.5 * (np.log(2 * np.pi * variances).sum(-1)[None] + (diff**2 / variances[None]).sum(-1))


def _logsumexp(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def fit_gmm(X, k=2, restarts=10, iters=300, tol=1e-7, var_floor=1e-3, seed=0):
    """Diagonal-covariance Gaussian mixture by EM; the best of several random restarts.

    Init: k-means++-style means (first a random point, then points far from the chosen ones), the
    global variance, equal weights. var_floor is relative: each variance is kept >= var_floor * that
    dimension's global variance (plus a tiny absolute floor), so no component collapses on a point.
    Returns dict(weights (k,), means (k, D), variances (k, D), loglik = mean log-likelihood per frame).
    """
    X = np.asarray(X, dtype=float)
    N, D = X.shape
    floor = var_floor * X.var(axis=0) + 1e-12
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        means = [X[rng.integers(N)]]
        for _ in range(k - 1):
            d2 = np.min([((X - m) ** 2).sum(1) for m in means], axis=0)
            means.append(X[rng.choice(N, p=d2 / d2.sum())] if d2.sum() > 0 else X[rng.integers(N)])
        means = np.array(means)
        variances = np.tile(np.maximum(X.var(axis=0), floor), (k, 1))
        weights = np.full(k, 1.0 / k)
        prev = -np.inf
        for _ in range(iters):
            logp = np.log(weights)[None] + _log_gauss(X, means, variances)  # E step
            norm = _logsumexp(logp, axis=1)
            ll = norm.mean()
            resp = np.exp(logp - norm[:, None])
            nk = resp.sum(0) + 1e-12  # M step
            weights = nk / N
            means = resp.T @ X / nk[:, None]
            variances = np.maximum(resp.T @ X**2 / nk[:, None] - means**2, floor)
            if ll - prev < tol:
                break
            prev = ll
        if best is None or ll > best["loglik"]:
            best = {"weights": weights, "means": means, "variances": variances, "loglik": float(ll)}
    return best


def assign(gmm, X):
    """Most likely component of each row of X."""
    return np.argmax(np.log(gmm["weights"])[None] + _log_gauss(np.asarray(X, float), gmm["means"], gmm["variances"]), axis=1)


def alignment(components, labels):
    """Fraction of frames whose component matches the label, under the better of the two mappings."""
    agree = np.mean(np.asarray(components) == np.asarray(labels))
    return float(max(agree, 1 - agree))


def side_of_component(components, labels):
    """For plotting: [side of component 0, side of component 1] under the better mapping."""
    return [0, 1] if np.mean(np.asarray(components) == np.asarray(labels)) >= 0.5 else [1, 0]


def lda_accuracy(X, y, groups, folds=5, shrink=0.1, seed=0):
    """Held-out accuracy of a two-class shrinkage LDA, folds split by group (episode).

    Pooled within-class covariance, shrunk toward its mean diagonal: (1 - shrink) S + shrink tr(S)/D I.
    Every frame of an episode is in the same fold, so frames of one pass are never on both sides.
    """
    X, y, groups = np.asarray(X, float), np.asarray(y), np.asarray(groups)
    ids = np.random.default_rng(seed).permutation(np.unique(groups))
    correct = 0
    for f in range(folds):
        test = np.isin(groups, ids[f::folds])
        Xtr, ytr = X[~test], y[~test]
        m0, m1 = Xtr[ytr == 0].mean(0), Xtr[ytr == 1].mean(0)
        resid = np.concatenate([Xtr[ytr == 0] - m0, Xtr[ytr == 1] - m1])
        S = np.atleast_2d(np.cov(resid, rowvar=False))
        S = (1 - shrink) * S + shrink * np.trace(S) / len(S) * np.eye(len(S))
        w = np.linalg.solve(S, m1 - m0)
        b = -w @ (m0 + m1) / 2 + np.log(np.mean(ytr == 1) / np.mean(ytr == 0))
        correct += np.sum((X[test] @ w + b > 0).astype(int) == y[test])
    return correct / len(y)


# ---- report ----

def analyze(demos, horizons, restarts=10, seed=0):
    """Fit and score every (target, H). Returns (rows for the table, per-H plot data)."""
    rows, plots = [], {}
    for H in horizons:
        targets, side, episode, pass_id, rel_end = build_targets(demos, H)
        plots[H] = {"side": side, "targets": targets, "gmm": {}}
        for name in TARGETS:
            X = targets[name]
            gmm = fit_gmm(X, restarts=restarts, seed=seed)
            comp = assign(gmm, X)
            plots[H]["gmm"][name] = (gmm, side_of_component(comp, side))
            rows.append({
                "target": name, "H": H, "frames": len(side), "passes": len(np.unique(pass_id)),
                "left": len(np.unique(pass_id[side == 0])), "right": len(np.unique(pass_id[side == 1])),
                "reach": float(np.median(rel_end)),
                "align": alignment(comp, side), "w_min": float(gmm["weights"].min()),
                "lda": lda_accuracy(X, side, episode, seed=seed),
                "sign": float(np.mean((X[:, 0] < 0) == (side == 0))) if name == "sum" else float("nan"),
            })
    return rows, plots


def print_table(rows):
    header = ["target", "H", "frames", "passes (L/R)", "reach rel", "align", "w_min", "lda", "sign"]
    table = [header] + [[
        r["target"], str(r["H"]), str(r["frames"]), f"{r['passes']} ({r['left']}/{r['right']})",
        f"{r['reach']:+.0f}", f"{r['align']:.3f}", f"{r['w_min']:.2f}", f"{r['lda']:.3f}",
        "-" if np.isnan(r["sign"]) else f"{r['sign']:.3f}",
    ] for r in rows]
    widths = [max(len(row[c]) for row in table) for c in range(len(header))]
    for row in table:
        print("  ".join(cell.ljust(w) for cell, w in zip(row, widths)))
    print("align: unsupervised 2-comp diag MoG vs pass side (0.5 = none); w_min: smaller weight; "
          "lda: labeled upper bound, episode-split 5-fold; sign: sum < 0 <-> left; "
          "reach rel: median rel at t+H (0 = alongside the box)")


def sanity(demos):
    """The per-frame steering by side at decision frames (background: ~-0.03 vs ~+0.01, std ~0.075)."""
    targets, side, *_ = build_targets(demos, 1)
    a = targets["steer"][:, 0]
    for s, name in ((0, "left"), (1, "right")):
        print(f"per-frame steering, {name} passes: mean {a[side == s].mean():+.3f}, std {a[side == s].std():.3f}")


def plot(plots, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    hs = list(plots)
    fig, axes = plt.subplots(2, len(hs), figsize=(4.2 * len(hs), 7.5), layout="constrained", squeeze=False)
    sides = [("left passes", SERIES[0]), ("right passes", SERIES[1])]
    for c, H in enumerate(hs):
        p = plots[H]
        for r, (name, ylabel) in enumerate([("steer", "steering (-1 = left)"),
                                            ("lateral", "d[t+k] - d[t] (+ = left)")]):
            ax = axes[r, c]
            X, x = p["targets"][name], np.arange(1, H + 1) if name == "lateral" else np.arange(H)
            for s, (label, color) in enumerate(sides):
                m, sd = X[p["side"] == s].mean(0), X[p["side"] == s].std(0)
                ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.15, lw=0)
                ax.plot(x, m, color=color, lw=2, label=f"{label} (mean ± std)")
            gmm, comp_side = p["gmm"][name]
            for k in range(len(gmm["weights"])):
                ax.plot(x, gmm["means"][k], color=TEXT, lw=1.5, ls="--" if comp_side[k] == 0 else ":",
                        label=f"component {k} mean, w={gmm['weights'][k]:.2f} (~{sides[comp_side[k]][0].split()[0]})")
            ax.axhline(0, color=GRID, lw=0.8)
            ax.set_title(f"{name}, H = {H}", fontsize=10, color=TEXT, loc="left")
            ax.set_xlabel("steps ahead of the decision frame", color=TEXT)
            if c == 0:
                ax.set_ylabel(ylabel, color=TEXT)
            ax.grid(axis="y", color=GRID, lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors=TEXT, labelsize=8)
            ax.legend(fontsize=7, frameon=False, loc="lower left" if name == "lateral" else "upper left")
    fig.suptitle("Chunked targets at obstacle decision frames: left vs right passes and the fitted "
                 "2-component diagonal MoG\n" + CAVEAT, fontsize=8, color=TEXT, wrap=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", nargs="?", default="data/plain")
    parser.add_argument("--episodes", type=int, help="only the first N demos (sorted), e.g. 51 = evals/human's set")
    parser.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    parser.add_argument("--rel", type=float, nargs=2, default=list(REL_WINDOW), metavar=("LO", "HI"),
                        help="decision frames: rel (units along the track to the box, < 0 = before) in [LO, HI]")
    parser.add_argument("--restarts", type=int, default=10, help="EM random restarts (best log-likelihood kept)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cache", help="npz of the replayed demos: written if missing, else read (skips ~5 s/demo)")
    parser.add_argument("--out", default=str(EVALS_DIR / "chunk_check.png"))
    args = parser.parse_args()

    demos = load_demos(args.data, tuple(args.rel), args.cache)[: args.episodes]
    print(f"{len(demos)} demos")
    sanity(demos)
    rows, plots = analyze(demos, args.horizons, args.restarts, args.seed)
    print_table(rows)
    print(CAVEAT)
    plot(plots, args.out)
    print(f"saved {args.out}")
