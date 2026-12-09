"""Tests for models/mog.py and its display panel (model_testing/mixture_panel.py, `watch --dist`).
Run with: .venv/bin/python -m pytest tests/
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # the panel test draws off screen

import numpy as np
import pygame
import pytest
import torch

from il.teleop import BAR_H, VIEW_H, VIEW_W
from model_testing.mixture_panel import PANEL_H, AutoScale, MixturePanel, densities, mixture_of
from model_testing.watch import act
from models.mog import K, MIN_SIGMA, NN


@pytest.fixture
def model():
    torch.manual_seed(0)
    return NN().eval()


def test_loss_is_a_finite_scalar_with_gradients_to_every_output(model):
    images, labels = torch.rand(4, 3, 96, 96), torch.rand(4, 1) * 2 - 1
    loss = model.loss(images, labels)
    assert loss.shape == () and torch.isfinite(loss)
    loss.backward()
    last = model.linear_head[-1]
    assert (last.weight.grad.abs().sum(dim=1) > 0).all()  # all 3K outputs get a gradient


def test_mixture_shapes_weights_and_sigma_floor(model):
    pi, mu, sigma = model.mixture(torch.rand(3, 3, 96, 96))
    assert pi.shape == mu.shape == sigma.shape == (3, K)
    assert torch.allclose(pi.sum(dim=1), torch.ones(3))
    assert (sigma >= MIN_SIGMA).all()


def test_predict_is_mu_of_the_highest_weight_component(model):
    x = torch.rand(5, 3, 96, 96)
    pi, mu, _ = model.mixture(x)
    expected = mu.gather(1, pi.argmax(dim=1, keepdim=True))
    assert torch.equal(model.predict(x), expected)
    assert model.predict(x).shape == (5, 1)


def test_act_and_mixture_of_on_an_env_frame(model):
    obs = np.random.default_rng(0).integers(0, 256, (96, 96, 3), dtype=np.uint8)
    pi, mu, sigma = mixture_of(model, obs, "cpu")
    assert pi.shape == mu.shape == sigma.shape == (K,)
    assert act(model, obs, "cpu")[0] == pytest.approx(np.clip(mu[np.argmax(pi)], -1, 1))


def test_densities_peak_at_mu_and_integrate_to_the_weight():
    xs = np.linspace(-3, 3, 6001)
    comps = densities([0.3, 0.7], [-0.5, 0.4], [0.1, 0.2], xs)
    assert xs[comps[0].argmax()] == pytest.approx(-0.5, abs=1e-3)
    assert xs[comps[1].argmax()] == pytest.approx(0.4, abs=1e-3)
    area = comps.sum(axis=1) * (xs[1] - xs[0])
    assert area == pytest.approx([0.3, 0.7], abs=1e-4)


def test_autoscale_jumps_up_and_decays_slowly():
    s = AutoScale(decay=0.9, floor=0.5)
    assert s.update(4.0) == 4.0
    assert s.update(1.0) == pytest.approx(3.6)
    for _ in range(200):
        s.update(0.0)
    assert s.value == 0.5


def test_panel_draws_off_screen():
    pygame.font.init()
    screen = pygame.Surface((VIEW_W, VIEW_H + BAR_H + PANEL_H))
    panel = MixturePanel()
    panel.draw(screen, np.array([0.5, 0.5]), np.array([-0.5, 1.7]), np.array([0.01, 0.1]))  # mu off-axis, sharp peak
    assert screen.get_at((VIEW_W // 2, VIEW_H + BAR_H + 1))[:3] == (20, 20, 20)  # panel background
