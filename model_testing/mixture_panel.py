"""The steering-distribution panel for `watch NAME --dist`: what a mixture model predicts each frame.

Drawn under the steering bar, on the same x-axis (steering -1..+1, pixel-aligned with the bar).
Each component k is drawn as pi_k * N(steer; mu_k, sigma_k) in its own color, and the white curve is
their sum: the full mixture density. Colors follow the component index, not the side, so you can
see whether a component stays "left" or swaps. The yellow line is the steering predict() picks for
this frame (the mu of the highest-weight component, clipped to [-1, 1] as act() does).

Works with any model that has mixture(x) -> (pi, mu, sigma), each (B, K) (models/mog.py).
"""

import math

import numpy as np
import pygame
import torch

from il.teleop import BAR_H, VIEW_H, VIEW_W
from models.dataset import preprocess

PANEL_H = 170
COLORS = [(255, 160, 60), (80, 160, 255), (120, 220, 120), (220, 110, 220)]  # by component index
TOTAL_COLOR = (255, 255, 255)
CHOSEN_COLOR = (255, 230, 0)
# Same x-axis as teleop.draw's steering bar: steering s is at x = CX + s * HALF.
CX, HALF = VIEW_W // 2, VIEW_W // 2 - 20


@torch.no_grad()
def mixture_of(model, obs, device):
    """One env observation -> (pi, mu, sigma) as numpy arrays of shape (K,)."""
    x = preprocess(obs).unsqueeze(0).to(device)
    return tuple(t[0].cpu().numpy() for t in model.mixture(x))


def densities(pi, mu, sigma, xs):
    """(K, N): pi_k * N(xs; mu_k, sigma_k) for each component k. Their sum over k is the mixture."""
    pi, mu, sigma = (np.asarray(a, dtype=np.float64)[:, None] for a in (pi, mu, sigma))
    z = (np.asarray(xs, dtype=np.float64)[None, :] - mu) / sigma
    return pi * np.exp(-0.5 * z**2) / (sigma * math.sqrt(2 * math.pi))


class AutoScale:
    """Top of the y-axis: jumps up to a taller peak at once, falls back slowly (decay per frame), so
    curves always fit without the axis jumping every frame."""

    def __init__(self, decay=0.97, floor=0.5):
        self.decay, self.floor, self.value = decay, floor, floor

    def update(self, peak):
        self.value = max(peak, self.floor, self.value * self.decay)
        return self.value


class MixturePanel:
    def __init__(self):
        self.scale = AutoScale()
        self.font = None  # created on first draw: needs pygame.font initialized
        self.xs = np.linspace(-1.0, 1.0, HALF + 1)  # one point per 2 pixels
        self.px = CX + self.xs * HALF

    def draw(self, screen, pi, mu, sigma):
        if self.font is None:
            self.font = pygame.font.SysFont(None, 20)
        top = VIEW_H + BAR_H
        plot_top, plot_bottom = top + 18, top + PANEL_H - 30
        pygame.draw.rect(screen, (20, 20, 20), (0, top, VIEW_W, PANEL_H))

        comps = densities(pi, mu, sigma, self.xs)
        total = comps.sum(axis=0)
        ymax = self.scale.update(float(total.max()))

        def points(ys):
            y = plot_bottom - np.minimum(ys / ymax, 1.0) * (plot_bottom - plot_top)
            return list(zip(self.px.tolist(), y.tolist()))

        # axis and ticks at -1, -0.5, 0, 0.5, 1 (0 in the bar's white)
        pygame.draw.line(screen, (90, 90, 90), (CX - HALF, plot_bottom), (CX + HALF, plot_bottom))
        for s in (-1.0, -0.5, 0.0, 0.5, 1.0):
            x = CX + int(s * HALF)
            pygame.draw.line(screen, (90, 90, 90), (x, plot_bottom), (x, plot_bottom + 4))
            if s == 0.0:
                pygame.draw.line(screen, (60, 60, 60), (x, plot_top), (x, plot_bottom))

        for k, ys in enumerate(comps):
            pygame.draw.lines(screen, COLORS[k % len(COLORS)], False, points(ys), 2)
        pygame.draw.lines(screen, TOTAL_COLOR, False, points(total), 1)

        chosen = float(np.clip(mu[int(np.argmax(pi))], -1.0, 1.0))
        x = CX + int(chosen * HALF)
        pygame.draw.line(screen, CHOSEN_COLOR, (x, plot_top - 4), (x, plot_bottom + 6), 2)

        # numbers: the y-axis top, then pi / mu / sigma per component, in its color
        screen.blit(self.font.render(f"density axis 0-{ymax:.1f}", True, (150, 150, 150)), (8, top + 2))
        y_text = top + PANEL_H - 20
        for k in range(len(pi)):
            label = f"#{k}  pi {pi[k]:.2f}  mu {mu[k]:+.2f}  sigma {sigma[k]:.3f}"
            screen.blit(self.font.render(label, True, COLORS[k % len(COLORS)]), (8 + k * 260, y_text))


# ---- action-chunking models: each component is a predicted steering trajectory ----

EXEC_SHADE = (34, 34, 48)  # background of the steps the actor executes before predicting again
PLAN_COLOR = (255, 255, 255)


def separation(mu, sigma):
    """How far apart the two components' trajectories are, in standard deviations: the distance
    between their means along the direction that separates them best (mu_0 - mu_1), measured with
    the per-step variance averaged over the two (diagonal covariance). ~0 = the same trajectory;
    above ~2-3 = clearly different modes. mu, sigma: (K, H); uses components 0 and 1."""
    d = np.asarray(mu[0], dtype=np.float64) - np.asarray(mu[1], dtype=np.float64)
    var = (np.asarray(sigma[0], dtype=np.float64) ** 2 + np.asarray(sigma[1], dtype=np.float64) ** 2) / 2
    return float(np.sqrt((d**2 / var).sum()))


class ChunkPanel:
    """`watch --dist` for action-chunking models (models/mog_action_chunking.py).

    x = steps into the future (0 = the frame on screen, H - 1 = the chunk's end), y = steering
    (up = left, the sign of steering's -1 = left flipped so "left" reads as up; 0 is the gray line).
    Each component's mean trajectory is a line with a +-1 sigma band, its color as in MixturePanel,
    drawn bolder the larger its weight pi; the highest-weight one (what predict() picks) is thickest.
    The shaded steps are the ones the actor executes from a chunk (--horizon). The white line is the
    rest of the chunk the car is executing right now, which was predicted some frames ago: compare
    it with the colored lines to see whether a new prediction would still agree.
    """

    def __init__(self, actor):
        self.actor = actor
        self.scale = AutoScale(floor=0.05)
        self.font = None

    def draw(self, screen, pi, mu, sigma):
        if self.font is None:
            self.font = pygame.font.SysFont(None, 20)
        K, H = mu.shape
        top = VIEW_H + BAR_H
        plot_top, plot_bottom = top + 18, top + PANEL_H - 30
        mid = (plot_top + plot_bottom) / 2
        left, width = CX - HALF, 2 * HALF
        pygame.draw.rect(screen, (20, 20, 20), (0, top, VIEW_W, PANEL_H))

        def x_of(t):
            return left + np.asarray(t) / max(H - 1, 1) * width

        plan = None
        if self.actor.chunk is not None and self.actor.i < self.actor.horizon:
            plan = self.actor.chunk[self.actor.i:self.actor.horizon]  # still to execute, from now
        reach = float(np.max(np.abs(mu) + sigma))
        if plan is not None and len(plan):
            reach = max(reach, float(np.max(np.abs(plan))))
        ymax = self.scale.update(reach)

        def y_of(steer):  # steering -1 (left) is drawn up
            return mid + np.clip(np.asarray(steer) / ymax, -1.0, 1.0) * (plot_bottom - plot_top) / 2

        # executed steps, zero line, step ticks
        pygame.draw.rect(screen, EXEC_SHADE, (left, plot_top, x_of(self.actor.horizon - 1) - left + 1,
                                              plot_bottom - plot_top))
        pygame.draw.line(screen, (70, 70, 70), (left, mid), (left + width, mid))
        for t in range(0, H, 10):
            pygame.draw.line(screen, (90, 90, 90), (x_of(t), plot_bottom), (x_of(t), plot_bottom + 4))

        steps = np.arange(H)
        best = int(np.argmax(pi))
        band = pygame.Surface(screen.get_size(), pygame.SRCALPHA)
        for k in range(K):
            color = COLORS[k % len(COLORS)]
            upper = list(zip(x_of(steps).tolist(), y_of(mu[k] - sigma[k]).tolist()))
            lower = list(zip(x_of(steps).tolist(), y_of(mu[k] + sigma[k]).tolist()))
            pygame.draw.polygon(band, (*color, int(25 + 70 * pi[k])), upper + lower[::-1])
        screen.blit(band, (0, 0))
        for k in sorted(range(K), key=lambda k: pi[k]):  # heaviest drawn last, on top
            base = COLORS[k % len(COLORS)]
            fade = 0.35 + 0.65 * float(pi[k])  # dim the light components
            color = tuple(int(c * fade) for c in base)
            points = list(zip(x_of(steps).tolist(), y_of(mu[k]).tolist()))
            pygame.draw.lines(screen, color, False, points, 3 if k == best else 1)
        if plan is not None and len(plan) > 1:
            t = np.arange(len(plan))
            pygame.draw.lines(screen, PLAN_COLOR, False, list(zip(x_of(t).tolist(), y_of(plan).tolist())), 1)

        # text: the axis, executed steps, separation, then pi per component
        head = (f"steering +-{ymax:.2f} (up = left)   steps 0-{H - 1}, executes {self.actor.horizon}"
                + (f"   separation {separation(mu, sigma):.1f} sigma" if K >= 2 else ""))
        screen.blit(self.font.render(head, True, (150, 150, 150)), (8, top + 2))
        y_text = top + PANEL_H - 20
        for k in range(K):
            label = f"#{k}  pi {pi[k]:.2f}  mean |mu| {np.abs(mu[k]).mean():.3f}  mean sigma {sigma[k].mean():.3f}"
            screen.blit(self.font.render(label, True, COLORS[k % len(COLORS)]), (8 + k * 330, y_text))
