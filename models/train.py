"""Train a policy by behavioral cloning on the recorded demos.

  .venv/bin/python -m models.train models.cnn:CNN --name cnn-v2
  .venv/bin/python -m models.train models.cnn:CNN --name cnn-v2 --epochs 10 --lr 3e-4
  .venv/bin/python -m models.train models.cnn:CNN --name cnn-v2-n30 --train-episodes 30
  .venv/bin/python -m models.train models.cnn:CNN --name cnn-v2-final --all-data
  .venv/bin/python -m models.train models.cnn:CNN --name cnn-v1-15ep-d1 --train-episodes 15 \
      --extra-data data/dagger/r1

The held-out set is always the first TEST_EPISODES (12) demos, ep_0000-ep_0011 (models/dataset.py);
training uses the next --train-episodes (default: all the rest). --extra-data folders (HG-DAgger
rounds, model_testing/dagger.py) only add to training: every episode in them, but only the frames
the human steered. The held-out set and --train-episodes apply to --data alone, so test loss is
always measured on the same plain demos.

The model class must define loss(images, labels), returning the batch-mean loss as a scalar
tensor; this file only runs the loop. Labels are (B, 1) steering, unless the class sets
HORIZON = H (action chunking, e.g. models/mog_action_chunking.py): then both the training and the
held-out set are Episodes_AC and labels are (B, H, 1), the action of each frame and the next H - 1.
The horizon comes only from the class, so the head and its labels can't disagree. It saves models/checkpoints/<name>.pth (the weights after the
last epoch) and <name>.json (the settings and per-epoch losses), which model_testing/evaluate.py
copies into its run.
"""

import argparse
import datetime
import importlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ExponentialLR

from models.dataset import TEST_EPISODES, Episodes, Episodes_AC, episode_files, split_episodes

CHECKPOINTS_DIR = Path("models/checkpoints")


def make_model(spec):
    """A fresh model from its class name, "module:Class" (e.g. "models.cnn:CNN")."""
    module_name, class_name = spec.split(":")
    return getattr(importlib.import_module(module_name), class_name)()


def model_horizon(model):
    """The model's action-chunk length: its class's HORIZON, or None (labels are single actions)."""
    horizon = getattr(model, "HORIZON", None)
    if horizon is not None and not (isinstance(horizon, int) and horizon >= 1):
        raise ValueError(f"{type(model).__name__}.HORIZON must be a positive int, got {horizon!r}")
    return horizon


def make_dataset(files, horizon, skip_after_takeover=0):
    """Episodes (labels (1,)) for single-action models, Episodes_AC (labels (horizon, 1)) for chunking."""
    if horizon is None:
        return Episodes(files, skip_after_takeover)
    return Episodes_AC(files, skip_after_takeover, horizon=horizon)


@torch.no_grad()  # measuring only: no gradients needed
def test_loss(model, loader, device):
    """Mean loss per frame over the held-out episodes."""
    model.eval()
    total = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        total += model.loss(images, labels).item() * len(images)  # batch mean -> batch sum
    return total / len(loader.dataset)


def train(spec, name, data="data/plain", epochs=10, lr=1e-3, batch_size=128, train_episodes=None,
          all_data=False, seed=0, device=None, out_dir=CHECKPOINTS_DIR, test_episodes=TEST_EPISODES,
          extra_data=(), skip_after_takeover=0):
    checkpoint = Path(out_dir) / f"{name}.pth"
    if checkpoint.exists():
        raise FileExistsError(f"{checkpoint} already exists: pick another --name")
    if device is None:
        device = torch.accelerator.current_accelerator() if torch.accelerator.is_available() else "cpu"

    print(f"Running on {device}")
    torch.manual_seed(seed)  # the initial weights and the batch order both come from this seed
    model = make_model(spec).to(device)
    horizon = model_horizon(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = ExponentialLR(optimizer, gamma=0.8)

    # all_data (the final model): nothing held out, training takes the first train_episodes of all
    train_files, test_files = split_episodes(data, n_test=0 if all_data else test_episodes,
                                             n_train=train_episodes)
    extra_data = [str(d) for d in extra_data]
    extra_files = [f for d in extra_data for f in episode_files(d)]
    for d in extra_data:
        if not episode_files(d):
            raise ValueError(f"--extra-data {d} has no episodes")
    train_set = make_dataset(train_files + extra_files, horizon, skip_after_takeover)
    extra_frames = sum(train_set.counts[len(train_files):])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(make_dataset(test_files, horizon), batch_size=256) if test_files else None
    print(f"train: {len(train_files)} episodes" + (f" + {len(extra_files)} extra" if extra_files else "")
          + f", {len(train_set):,} frames" + (f" ({extra_frames:,} extra)" if extra_files else "")
          + f" | test: {len(test_files)} episodes"
          + (f" | action chunks of {horizon} (frames with a full chunk ahead)" if horizon else ""))

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = model.loss(images, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        epoch_lr = optimizer.param_groups[0]["lr"]  # the rate this epoch trained with, before the step
        scheduler.step()
        train_loss = running_loss / len(train_loader)
        test = test_loss(model, test_loader, device) if test_loader else None
        history.append({"epoch": epoch, "lr": epoch_lr, "train_loss": train_loss, "test_loss": test})
        print(f"epoch {epoch}/{epochs}: train loss {train_loss:.6f}"
              + (f", test loss {test:.6f}" if test is not None else ""))

    doc = (importlib.import_module(spec.split(":")[0]).__doc__ or "").strip().split("\n")[0].split(". ")
    sidecar = {
        "model": spec,
        "model_doc": doc[0].rstrip(".") + "." if doc[0] else "",  # "MSE policy with 3 conv layers.": shown by the dashboard
        "optimizer": type(optimizer).__name__,
        "data": str(data),
        "all_data": all_data,
        "train_episodes": len(train_files),  # from --data only; extra_episodes are on top
        "train_frames": len(train_set),  # everything trained on, extra_frames included
        # action-chunk length (the class's HORIZON), or None: labels were single actions. With
        # chunks, frames without a full chunk of training frames ahead aren't in train_frames.
        "horizon": horizon,
        "test_episodes": len(test_files),
        "train_files": [f.stem for f in train_files],
        "test_files": [f.stem for f in test_files],
        # HG-DAgger data: whole episodes, of which only the human-steered frames count
        "extra_data": extra_data,
        "extra_episodes": len(extra_files),
        "extra_frames": extra_frames,
        "extra_files": [str(f) for f in extra_files],
        "skip_after_takeover": skip_after_takeover,
        "epochs": epochs,
        "lr": lr,
        # its type and settings, e.g. {"name": "ExponentialLR", "gamma": 0.8}; older sidecars have no
        # "scheduler" (a constant lr). Stepped once per epoch; history[i]["lr"] is the rate used.
        "scheduler": {"name": type(scheduler).__name__,
                      **{k: v for k, v in scheduler.state_dict().items()
                         if not k.startswith("_") and k not in ("base_lrs", "last_epoch")}},
        "batch_size": batch_size,
        "seed": seed,
        "history": history,
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), checkpoint)
    checkpoint.with_suffix(".json").write_text(json.dumps(sidecar, indent=2) + "\n")
    print(f"saved {checkpoint}")
    return sidecar


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help='model class as "module:Class", e.g. models.cnn:CNN')
    parser.add_argument("--name", required=True, help="saves models/checkpoints/<name>.pth")
    parser.add_argument("--data", default="data/plain")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--train-episodes", type=int, default=None,
                        help="train on this many episodes, the first after the held-out set (default: all)")
    parser.add_argument("--all-data", action="store_true", help="train on every episode (final model)")
    parser.add_argument("--seed", type=int, default=0, help="initial weights and batch order")
    parser.add_argument("--extra-data", action="append", default=[], metavar="DIR",
                        help="HG-DAgger folder added to training (human-steered frames only); repeatable")
    parser.add_argument("--skip-after-takeover", type=int, default=0, metavar="N",
                        help="drop the first N human frames of each takeover (reaction time)")
    args = parser.parse_args()
    train(args.model, args.name, args.data, args.epochs, args.lr, args.batch_size,
          args.train_episodes, args.all_data, args.seed, extra_data=args.extra_data,
          skip_after_takeover=args.skip_after_takeover)
