"""Everything the dashboard shows, read from evals/ on every request (no caching, no build step).

load_all() turns each evals/<run>/ folder (run.json, episodes.csv, obstacles.csv, seed0.gif) into
one JSON-ready dict. The architecture comes from run.json's policy.summary (str(model)), parsed by
parse_summary(), not from importing the model class: checkpoints are gitignored and a class can
change after its run, but the summary string stays in the committed run.json.

No torch or gym import here, so the server starts instantly and the parser is testable alone.
"""

import ast
import csv
import json
import math
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EVALS_DIR = Path("evals")
GIF_NAME = "seed0.gif"
INPUT_SHAPE = (3, 96, 96)  # models/dataset.py: preprocess -> (C, H, W)

# Same order as model_testing/evaluate.py's METRICS; definitions from its module docstring.
# better: "up" / "down" / "human" (closer to the human baseline is better).
METRICS = [
    {"key": "tiles_frac", "label": "Track covered", "better": "up", "fmt": "pct",
     "desc": "Fraction of the lap's road tiles the car drove over."},
    {"key": "wheels_on_road", "label": "Wheels on road", "better": "up", "fmt": "num2",
     "desc": "Mean number of wheels touching road per step (0-4)."},
    {"key": "hit_rate", "label": "Obstacle hit rate", "better": "down", "fmt": "pct",
     "desc": "Obstacles hit / obstacles reached, pooled over episodes."},
    {"key": "center_dev", "label": "Center deviation", "better": "down", "fmt": "num2",
     "desc": "Mean distance from the centerline away from obstacles (0 = center, 1 = road edge)."},
    {"key": "jerk", "label": "Steering jerk", "better": "down", "fmt": "num4",
     "desc": "Mean change in steering between consecutive steps: how twitchy the policy is."},
    {"key": "straight_steer", "label": "Straight-line steer", "better": "down", "fmt": "num3",
     "desc": "Mean |steer| on clear straights, where ~0 is needed: drift or wobble."},
    {"key": "first_offroad_step", "label": "First off-road step", "better": "up", "fmt": "int",
     "desc": "First step with no wheel on the road (episode length if it never left)."},
    {"key": "left_frac", "label": "Left passes", "better": "human", "fmt": "pct",
     "desc": "Clean left passes / clean passes. Demos pass both sides, so closer to human is better."},
]

SPLITS = {"dev": range(0, 50), "test": range(500, 600)}  # model_testing/evaluate.py: SPLITS


# ---- architecture: str(model) -> layers with shapes and parameter counts ----

LINE = re.compile(r"^(\s*)\((\w+)\): (\w+)\((.*)\)$")  # a leaf module on one line
CONTAINER = re.compile(r"^(\s*)\((\w+)\): (\w+)\($")  # opens a nested module
ACTIVATIONS = {"ReLU", "LeakyReLU", "ELU", "GELU", "SiLU", "Tanh", "Sigmoid", "Softplus", "Mish",
               "Hardtanh", "PReLU"}


def parse_args(text):
    """'3, 16, kernel_size=(3, 3), bias=True' -> ([3, 16], {"kernel_size": (3, 3), "bias": True})."""
    call = ast.parse(f"f({text})", mode="eval").body

    def value(node):
        try:
            return ast.literal_eval(node)
        except ValueError:  # bare names in reprs, e.g. padding_mode=circular
            return ast.unparse(node)

    return [value(a) for a in call.args], {k.arg: value(k.value) for k in call.keywords}


def pair(v):
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


def conv_out(n, k, s, p, d=1):
    return math.floor((n + 2 * p - d * (k - 1) - 1) / s + 1)


def layer_info(kind, args, kw, shape):
    """(output shape or None, parameter count, formula string, extra dict) of one layer."""
    if shape is None:
        return None, None, "", {}
    if kind == "Conv2d":
        c_in, c_out = args[0], args[1]
        (kh, kw_), (sh, sw) = pair(kw.get("kernel_size", args[2] if len(args) > 2 else 1)), pair(kw.get("stride", 1))
        (ph, pw), (dh, dw) = pair(kw.get("padding", 0)), pair(kw.get("dilation", 1))
        groups, bias = kw.get("groups", 1), kw.get("bias", True)
        _, h, w = shape
        out = (c_out, conv_out(h, kh, sh, ph, dh), conv_out(w, kw_, sw, pw, dw))
        weights = kh * kw_ * (c_in // groups) * c_out
        params = weights + (c_out if bias else 0)
        formula = f"{kh}·{kw_}·{c_in // groups}·{c_out}" + (f" + {c_out}" if bias else "") + f" = {params:,}"
        return out, params, formula, {"kernel": [kh, kw_], "stride": [sh, sw], "padding": [ph, pw],
                                      "in_channels": c_in, "out_channels": c_out}
    if kind in ("MaxPool2d", "AvgPool2d"):
        k = pair(kw.get("kernel_size", args[0] if args else 1))
        s = pair(kw.get("stride", args[1] if len(args) > 1 else None) or k)
        p, d = pair(kw.get("padding", 0)), pair(kw.get("dilation", 1))
        _, h, w = shape
        out = (shape[0], conv_out(h, k[0], s[0], p[0], d[0]), conv_out(w, k[1], s[1], p[1], d[1]))
        return out, 0, "no weights", {"kernel": list(k), "stride": list(s)}
    if kind == "Flatten":
        return (math.prod(shape),), 0, "no weights", {}
    if kind == "Linear":
        n_in = kw.get("in_features", args[0] if args else None)
        n_out = kw.get("out_features", args[1] if len(args) > 1 else None)
        bias = kw.get("bias", True)
        ok = math.prod(shape) == n_in
        params = n_in * n_out + (n_out if bias else 0)
        formula = f"{n_in:,}·{n_out:,}" + (f" + {n_out:,}" if bias else "") + f" = {params:,}"
        return ((n_out,) if ok else None), params, formula, {"in_features": n_in, "out_features": n_out}
    if kind in ("BatchNorm1d", "BatchNorm2d"):
        c = args[0] if args else shape[0]
        params = 2 * c if kw.get("affine", True) else 0
        return shape, params, f"2·{c} = {params}" if params else "no weights", {}
    if kind in ACTIVATIONS or kind.startswith("Dropout") or kind == "Identity":
        return shape, (1 if kind == "PReLU" else 0), "no weights", {"p": kw.get("p")} if "p" in kw else {}
    return None, None, "", {}  # unknown layer: shapes after it are unknown too


def parse_summary(summary, input_shape=INPUT_SHAPE):
    """Leaf layers of str(model), in order, with in/out shapes, parameters and receptive field.

    Receptive field: the side of the input-frame patch one unit of a conv/pool output depends on
    (rf grows by (k-1)*jump per layer; jump, the input-pixel distance between neighboring units,
    multiplies by the stride).
    """
    layers, stack, shape = [], [], tuple(input_shape)
    rf, jump = 1, 1
    for raw in summary.splitlines()[1:]:  # the first line is the model class, e.g. "CNN("
        if m := CONTAINER.match(raw):
            stack.append((len(m.group(1)), m.group(2)))
            continue
        if raw.strip() == ")":
            if stack:
                stack.pop()
            continue
        m = LINE.match(raw)
        if not m:
            continue
        name, kind, argtext = m.group(2), m.group(3), m.group(4)
        try:
            args, kw = parse_args(argtext)
        except SyntaxError:
            args, kw = [], {}
        out, params, formula, extra = layer_info(kind, args, kw, shape)
        if kind in ("Conv2d", "MaxPool2d", "AvgPool2d") and out is not None:
            k, s = extra["kernel"][0], extra["stride"][0]
            rf, jump = rf + (k - 1) * jump, jump * s
            extra["receptive_field"] = rf
        layers.append({
            "path": ".".join([g for _, g in stack] + [name]),
            "group": stack[-1][1] if stack else "",
            "type": kind,
            "args": argtext,
            "in_shape": list(shape) if shape is not None else None,
            "out_shape": list(out) if out is not None else None,
            "params": params,
            "formula": formula,
            **extra,
        })
        shape = out
    return layers


# ---- runs ----

def infer_split(run):
    if run["policy"]["kind"] == "human":
        return "human"
    if split := run.get("eval", {}).get("split"):
        return split
    seeds = run.get("eval", {}).get("seeds", [])
    for name, r in SPLITS.items():
        if seeds and all(s in r for s in seeds):
            return name
    return "other"


def read_csv(path):
    """Rows with numbers and booleans converted."""
    if not path.exists():
        return []

    def convert(v):
        if v in ("True", "False"):
            return v == "True"
        try:
            f = float(v)
        except ValueError:
            return v
        if math.isnan(f):
            return None
        return int(f) if f.is_integer() and "." not in v and "e" not in v.lower() else f

    with open(path) as f:
        return [{k: convert(v) for k, v in row.items()} for row in csv.DictReader(f)]


def module_doc(spec):
    """First docstring line of the model's module, read from source without importing it (sidecars
    from before models/train.py recorded "model_doc"). None if the file is gone."""
    path = REPO.joinpath(*spec.split(":")[0].split(".")).with_suffix(".py")
    try:
        doc = ast.get_docstring(ast.parse(path.read_text())) or ""
    except (OSError, SyntaxError):
        return None
    return first_sentence(doc)


def first_sentence(doc):
    """'MSE policy with 3 conv layers. Train with ...' -> 'MSE policy with 3 conv layers.'"""
    line = (doc or "").strip().split("\n")[0]
    return (line.split(". ")[0].rstrip(".") + ".") if line else None


def training_info(training):
    if not training:
        return None
    t = dict(training)
    t.setdefault("optimizer", "Adam (train.py default)")
    if not t.get("model_doc"):
        t["model_doc"] = module_doc(t.get("model", ""))
    hist = t.get("history") or []
    t["final_train_loss"] = hist[-1]["train_loss"] if hist else None
    t["final_test_loss"] = hist[-1].get("test_loss") if hist else None
    return t


def load_run(d):
    run = json.loads((d / "run.json").read_text())
    policy = run["policy"]
    obstacles = read_csv(d / "obstacles.csv")
    outcomes = {}
    for o in obstacles:
        outcomes[o["outcome"]] = outcomes.get(o["outcome"], 0) + 1
    arch = None
    if policy.get("summary"):
        layers = parse_summary(policy["summary"])
        total = sum(l["params"] or 0 for l in layers)
        arch = {"layers": layers, "input_shape": list(INPUT_SHAPE), "total_params": total,
                "matches_recorded": total == policy.get("parameters"),
                "unknown_layers": sorted({l["type"] for l in layers if l["params"] is None})}
    gif = d / GIF_NAME
    return {
        "name": run["name"],
        "created": run["created"],
        "note": run.get("note", ""),
        "kind": policy["kind"],
        "split": infer_split(run),
        "policy": policy,
        "architecture": arch,
        "training": training_info(run.get("training")),
        "eval": run.get("eval", {}),
        "code": run.get("code", {}),
        "metrics": run.get("metrics", {}),
        "end_reasons": run.get("end_reasons", {}),
        "steer_hist": run.get("steer_hist"),
        "episodes": read_csv(d / "episodes.csv"),
        "obstacle_outcomes": outcomes,
        "d_obs": [o["d_obs"] for o in obstacles if o["outcome"] != "not_reached" and o["d_obs"] is not None],
        "gif": f"media/{run['name']}/{GIF_NAME}?v={int(gif.stat().st_mtime)}" if gif.exists() else None,
    }


def load_all(evals_dir=EVALS_DIR):
    runs, warnings = [], []
    for d in sorted(Path(evals_dir).iterdir()) if Path(evals_dir).exists() else []:
        if not (d / "run.json").exists():
            continue
        try:
            runs.append(load_run(d))
        except Exception as e:  # one broken run shouldn't take the page down
            warnings.append(f"{d.name}: {type(e).__name__}: {e}")
    runs.sort(key=lambda r: r["created"])
    return {"runs": runs, "metrics": METRICS, "warnings": warnings}


def clean(x):
    """NaN/inf -> None, recursively: JSON has no NaN (run.json may hold some)."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def run_dir(name, evals_dir=EVALS_DIR):
    """evals/<name> if it's a run folder; None for anything else (including path tricks)."""
    d = Path(evals_dir) / name
    if "/" in name or "\\" in name or name.startswith(".") or not (d / "run.json").exists():
        return None
    return d
