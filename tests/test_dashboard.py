"""dashboard/data.py: the architecture parser and the evals/ loader."""

import json

import pytest
import torch

from dashboard.data import clean, load_all, parse_summary, run_dir
from models.train import make_model

FIRSTTEST_SUMMARY = """CNN(
  (conv_layers): Sequential(
    (0): Conv2d(3, 16, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1))
    (1): ReLU()
    (2): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
    (3): Conv2d(16, 32, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
    (4): ReLU()
    (5): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  )
  (linear_head): Sequential(
    (0): Flatten(start_dim=1, end_dim=-1)
    (1): Linear(in_features=4608, out_features=512, bias=True)
    (2): ReLU()
    (3): Linear(in_features=512, out_features=32, bias=True)
    (4): ReLU()
    (5): Linear(in_features=32, out_features=1, bias=True)
  )
)"""


def test_firsttest_summary():
    layers = parse_summary(FIRSTTEST_SUMMARY)
    assert sum(l["params"] for l in layers) == 2381345, "the parameter count recorded in its run.json"
    assert [l["path"] for l in layers][:2] == ["conv_layers.0", "conv_layers.1"]
    assert layers[0]["out_shape"] == [16, 48, 48]
    assert layers[5]["out_shape"] == [32, 12, 12]
    assert layers[6]["out_shape"] == [4608]
    assert layers[-1]["out_shape"] == [1]
    assert layers[0]["formula"] == "3·3·3·16 + 16 = 448"
    assert [l.get("receptive_field") for l in layers if l["type"] != "ReLU"][:4] == [3, 5, 13, 17]


@pytest.mark.parametrize("spec", ["models.cnn:CNN", "models.firsttest:CNN"])
def test_matches_torch(spec):
    """Shapes and parameter counts agree with the real module, layer by layer."""
    model = make_model(spec).eval()
    shapes = []
    leaves = [m for m in model.modules() if not list(m.children())]
    hooks = [m.register_forward_hook(lambda m, i, o: shapes.append(list(o.shape[1:]))) for m in leaves]
    with torch.no_grad():
        model(torch.zeros(1, 3, 96, 96))
    for h in hooks:
        h.remove()
    layers = parse_summary(str(model))
    assert [l["out_shape"] for l in layers] == shapes
    assert [l["params"] for l in layers] == [sum(p.numel() for p in m.parameters()) for m in leaves]


def test_unknown_layer_stops_shapes():
    layers = parse_summary("Net(\n  (a): Conv2d(3, 8, kernel_size=(3, 3), stride=(1, 1))\n  (b): Weird()\n  (c): ReLU()\n)")
    assert layers[0]["out_shape"] == [8, 94, 94]
    assert layers[1]["params"] is None and layers[1]["out_shape"] is None
    assert layers[2]["out_shape"] is None


def write_run(d, **over):
    d.mkdir(parents=True)
    run = {"name": d.name, "created": "2026-01-01T00:00:00", "note": "",
           "policy": {"kind": "model", "model": "models.firsttest:CNN", "parameters": 2381345,
                      "summary": FIRSTTEST_SUMMARY, "checkpoint": "x.pth"},
           "training": None, "eval": {"seeds": list(range(10))}, "metrics": {"tiles_frac": {"mean": float("nan")}}}
    run.update(over)
    (d / "run.json").write_text(json.dumps(run))
    (d / "episodes.csv").write_text("seed,end_reason,steps,left_road\n0,time_limit,2000,True\n")
    (d / "obstacles.csv").write_text("seed,obstacle,track_idx,outcome,d_obs\n0,0,46,hit,1.5\n0,1,90,not_reached,nan\n")


def test_load_all(tmp_path):
    write_run(tmp_path / "b", created="2026-01-02T00:00:00", eval={"split": "test", "seeds": [500]})
    write_run(tmp_path / "a")
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "run.json").write_text("{")
    (tmp_path / "a" / "seed0.gif").write_bytes(b"GIF89a")
    data = load_all(tmp_path)
    assert [r["name"] for r in data["runs"]] == ["a", "b"], "oldest first"
    a, b = data["runs"]
    assert (a["split"], b["split"]) == ("dev", "test"), "inferred from seeds when not recorded"
    assert a["gif"].startswith("media/a/seed0.gif?v=") and b["gif"] is None
    assert a["episodes"] == [{"seed": 0, "end_reason": "time_limit", "steps": 2000, "left_road": True}]
    assert a["obstacle_outcomes"] == {"hit": 1, "not_reached": 1} and a["d_obs"] == [1.5]
    assert a["architecture"]["matches_recorded"]
    assert len(data["warnings"]) == 1 and data["warnings"][0].startswith("broken")
    json.dumps(clean(data), allow_nan=False)  # NaN metrics become null


def test_run_dir_rejects_paths(tmp_path):
    write_run(tmp_path / "a")
    assert run_dir("a", tmp_path) == tmp_path / "a"
    assert run_dir("../a", tmp_path) is None
    assert run_dir("missing", tmp_path) is None
