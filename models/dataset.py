from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from il.episodes import load_episode


HUD_ROWS = 12  # rows 84-95: CarRacing's indicator bar (speed, ABS, steering, gyro)


def remove_HUD(obs):
    """(96, 96, 3) frame -> a copy with the indicator bar blacked out. Needs HWC (rows first)."""
    obs = obs.copy()
    obs[-HUD_ROWS:] = 0
    return obs


def preprocess(obs):
    """One env observation -> model input: (96, 96, 3) uint8 -> (3, 96, 96) float32 in [0, 1].

    Training (Episodes) and driving (model_testing/watch.py) both call this, so the model always sees inputs
    prepared the same way. Change preprocessing here, never in just one of them.
    """
    obs = remove_HUD(obs)  # before the permute: rows are axis 0 only in HWC
    return torch.from_numpy(obs).permute(2, 0, 1).float() / 255


def episode_files(folder="data/plain"):
    """Every episode file in folder, sorted so the order is the same on every machine."""
    return sorted(Path(folder).glob("*.npz"))


TEST_EPISODES = 12  # ep_0000-ep_0011: the fixed held-out set


def split_episodes(folder="data/plain", n_test=TEST_EPISODES, n_train=None):
    """(train_files, test_files): the first n_test episodes (by filename) are held out; training
    takes the next n_train (default: all the rest).

    Fixed by position, not shuffled, so recording more demos only adds new episodes to training and
    never moves an old one across the split: every run's test loss is measured on the same demos.
    Splitting by episode instead of by frame keeps near-identical neighboring frames
    from landing on both sides of the split.
    """
    files = episode_files(folder)
    test, rest = files[:n_test], files[n_test:]
    if len(test) < n_test:
        raise ValueError(f"{folder} has {len(files)} episodes: fewer than the {n_test} held out")
    if n_train is None:
        n_train = len(rest)
    if not 1 <= n_train <= len(rest):
        raise ValueError(f"asked for {n_train} training episodes; {folder} has {len(rest)} after the "
                         f"{n_test} held out")
    return rest[:n_train], test


def training_frames(arrays, skip_after_takeover=0):
    """Bool mask (T,) of an episode's frames to train on.

    Plain demos have no "expert" array: every frame is the human's, so all are kept. HG-DAgger
    episodes (model_testing/dagger.py) keep only the frames the human steered: the policy's own
    actions aren't labels. skip_after_takeover drops the first N expert frames of each takeover,
    while the human is still reacting (labels there are mostly the policy's steering).
    """
    T = len(arrays["action"])
    if "expert" not in arrays:
        return np.ones(T, dtype=bool)
    expert = arrays["expert"].astype(bool)
    keep = expert.copy()
    if skip_after_takeover > 0:
        starts = np.flatnonzero(expert & ~np.r_[False, expert[:-1]])  # rising edges of the mask
        for s in starts:
            keep[s:s + skip_after_takeover] = False
    return keep


class Episodes(Dataset):
    """Frames and steering labels from a list of episode files (default: all of data/plain).

    From HG-DAgger episodes only the human-steered frames are loaded (training_frames).
    self.counts[i] is the number of frames loaded from self.files[i].
    """

    def __init__(self, files=None, skip_after_takeover=0):
        self.files = list(files) if files is not None else episode_files()
        if not self.files:
            raise ValueError("Episodes got no episode files")

        f, l, self.counts = [], [], []
        for path in self.files:
            arrays, meta = load_episode(path)
            keep = training_frames(arrays, skip_after_takeover)
            f.append(arrays["obs"][keep])
            l.append(arrays["action"][keep])
            self.counts.append(int(keep.sum()))

        self.features = np.concatenate(f)  # (N, 96, 96, 3) uint8
        self.labels = np.concatenate(l)    # (N, 1) float32

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        feature = preprocess(self.features[idx])  # (3, 96, 96), HUD blacked out
        label = torch.from_numpy(self.labels[idx]).float()  # (1,) steering
        return (feature, label)



HORIZON = 60  # action chunk length: each frame's label is its own action and the next 59


def chunk_starts(keep, horizon):
    """Indices t where keep[t : t + horizon] is all True: frames with a full chunk of training
    labels ahead of them, inside this one episode.

    Plain demos (keep all True): every frame but the last horizon - 1. HG-DAgger episodes: only
    frames inside a run of >= horizon consecutive kept (human-steered) frames, and not its last
    horizon - 1, so a chunk never contains a policy-driven frame.
    """
    if len(keep) < horizon:
        return np.empty(0, dtype=int)
    full = np.lib.stride_tricks.sliding_window_view(keep, horizon).all(axis=1)  # (T - horizon + 1,)
    return np.flatnonzero(full)


class Episodes_AC(Dataset):
    """Frames and action-chunk labels from a list of episode files (default: all of data/plain).

    The label of frame t is the actions of frames t .. t + horizon - 1, shape (horizon, 1). Only
    frames with a full chunk of training frames ahead are loaded (chunk_starts), and chunks are cut
    per episode, so one never runs into the next episode. From HG-DAgger episodes that means only
    frames inside long enough human-steered stretches (training_frames, after skip_after_takeover).
    self.counts[i] is the number of frames loaded from self.files[i].
    """

    def __init__(self, files=None, skip_after_takeover=0, horizon=HORIZON):
        self.files = list(files) if files is not None else episode_files()
        if not self.files:
            raise ValueError("Episodes_AC got no episode files")
        self.horizon = horizon

        f, l, self.counts = [], [], []
        for path in self.files:
            arrays, meta = load_episode(path)
            keep = training_frames(arrays, skip_after_takeover)
            starts = chunk_starts(keep, horizon)
            window = starts[:, None] + np.arange(horizon)  # (n, horizon) frame indices of each chunk
            f.append(arrays["obs"][starts])
            l.append(arrays["action"][window])  # (n, horizon, 1)
            self.counts.append(len(starts))

        self.features = np.concatenate(f)  # (N, 96, 96, 3) uint8
        self.labels = np.concatenate(l)    # (N, horizon, 1) float32
        if len(self.features) == 0:
            raise ValueError(f"no frame in these episodes has {horizon} training frames ahead of it")

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        feature = preprocess(self.features[idx])  # (3, 96, 96), HUD blacked out
        label = torch.from_numpy(self.labels[idx]).float()  # (horizon, 1) steering chunk
        return (feature, label)