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


class Episodes(Dataset):
    """Frames and steering labels from a list of episode files (default: all of data/plain)."""

    def __init__(self, files=None):
        self.files = list(files) if files is not None else episode_files()
        if not self.files:
            raise ValueError("Episodes got no episode files")

        f, l = [], []
        for path in self.files:
            arrays, meta = load_episode(path)
            f.append(arrays["obs"])
            l.append(arrays["action"])

        self.features = np.concatenate(f)  # (N, 96, 96, 3) uint8
        self.labels = np.concatenate(l)    # (N, 1) float32

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        feature = preprocess(self.features[idx])  # (3, 96, 96), HUD blacked out
        label = torch.from_numpy(self.labels[idx]).float()  # (1,) steering
        return (feature, label)
