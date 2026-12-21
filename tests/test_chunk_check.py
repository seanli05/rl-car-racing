"""Tests for model_testing/chunk_check.py. Run with: .venv/bin/python -m pytest tests/

Synthetic data only: the EM, window extraction and alignment, where the answer is known.
"""

import numpy as np
import pytest

from model_testing.chunk_check import (
    alignment, assign, build_targets, fit_gmm, lda_accuracy, valid_frames, windows,
)


def two_clusters(n=1000, D=8, gap=3.0, seed=0):
    """Two diagonal Gaussians, 60/40, means -gap/2 and +gap/2 in every dimension."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.4).astype(int)
    scale = rng.uniform(0.5, 2.0, size=D)  # different scale per dimension: the floor is relative
    X = (np.where(y[:, None] == 1, gap / 2, -gap / 2) + rng.normal(size=(n, D))) * scale
    return X, y, scale


def test_em_recovers_two_separated_clusters():
    X, y, scale = two_clusters()
    gmm = fit_gmm(X, restarts=5, seed=1)
    assert alignment(assign(gmm, X), y) > 0.99
    order = np.argsort(gmm["means"][:, 0])  # component of cluster 0 (negative mean) first
    np.testing.assert_allclose(gmm["means"][order], np.stack([-1.5 * scale, 1.5 * scale]), atol=0.2 * scale.max())
    np.testing.assert_allclose(gmm["variances"][order], np.stack([scale**2, scale**2]), rtol=0.25)
    np.testing.assert_allclose(gmm["weights"][order], [0.6, 0.4], atol=0.05)


def test_em_keeps_variance_floor():
    X = np.zeros((50, 2))
    X[25:] = 1.0  # two exact points: without a floor the variances would go to 0
    gmm = fit_gmm(X, restarts=3, var_floor=1e-3)
    assert np.all(gmm["variances"] >= 1e-3 * X.var(axis=0))
    assert np.isfinite(gmm["loglik"])


def test_alignment_is_chance_on_shuffled_labels():
    X, y, _ = two_clusters(n=4000)
    comp = assign(fit_gmm(X, restarts=3), X)
    shuffled = np.random.default_rng(2).permutation(y)
    assert alignment(comp, shuffled) == pytest.approx(0.5, abs=0.03)
    assert alignment(comp, 1 - y) == alignment(comp, y)  # either component<->side mapping


def test_windows_never_cross_the_episode_end():
    T, H = 30, 10
    frames = valid_frames(np.arange(T), T, H)
    assert frames.max() == T - H - 1  # lateral reads d[t + H], the last index
    x = np.arange(T, dtype=float)
    w = windows(x, frames, H, offset=1)
    assert w.max() == T - 1
    np.testing.assert_array_equal(windows(x, [3], 4), [[3, 4, 5, 6]])
    with pytest.raises(AssertionError):
        windows(x, [T - H], H, offset=1)


def test_build_targets_stays_inside_each_episode():
    """Two episodes back to back: no window of the first may contain values of the second."""
    T, H = 25, 10
    demos = []
    for e, sign in enumerate((-1.0, 1.0)):
        steer = np.full(T, sign)  # episode 0 is all -1, episode 1 all +1
        d = np.arange(T, dtype=float) * -sign
        rel = np.linspace(-60, 10, T)
        passes = [{"side": e, "frames": np.arange(T), "rel": rel}]  # every frame, even near the end
        demos.append((steer, d, passes))
    targets, side, episode, _, _ = build_targets(demos, H)
    assert len(side) == 2 * (T - H)
    for e, sign in enumerate((-1.0, 1.0)):
        np.testing.assert_array_equal(targets["steer"][episode == e], sign)
        np.testing.assert_allclose(targets["lateral"][episode == e], -sign * np.arange(1, H + 1)[None].repeat(T - H, 0))
        np.testing.assert_array_equal(targets["sum"][episode == e], sign * H)


def test_lda_separates_clusters_and_is_chance_on_noise():
    X, y, _ = two_clusters(n=2000, gap=2.0)
    groups = np.arange(len(y)) // 40
    assert lda_accuracy(X, y, groups) > 0.9
    noise = np.random.default_rng(3).normal(size=X.shape)
    assert lda_accuracy(noise, y, groups) < 0.65  # no better than always guessing the 60% class
