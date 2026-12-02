#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.7", "numpy", "pandas", "scipy"]
# ///
"""Audit and compare an Atom-JEPA E1 batch. Run from the repo with uv run part3/analyze_e1.py.

Scores come from validation_metrics.json at each seed's validation-selected epoch.
Means and bands use sample SD. Contrasts are paired by seed, oriented so positive
favours the first mode. Intervals are pointwise 95% paired t intervals. Two-sided
paired t-test p-values are Holm-adjusted across the three comparisons per task.
These inferences describe training-seed variability on one fixed split.
"""
import argparse
from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

PART3 = Path(__file__).resolve().parent
REPO_ROOT = PART3.parent
sys.path.insert(0, str(REPO_ROOT))  # Reuse the plotting helpers from part4.
from part4.chemberta.miguel.figures.make_figures import C1, C2, C3, DASH, band, frame
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


TASKS = {"regression": ("macro_ST-RAE", "MA-ST-RAE ↓"), "classification": ("macro_MCC", "Mean MCC ↑")}
MODES = {"full": (False, 0), "frozen": (True, 0), "freeze5": (False, 5)}
SEEDS = range(42, 47)
COLORS = [C1, C2, C3]
LABELS = ["Full", "Frozen", "Freeze 5"]


def read_run(path, task, mode, seed, *, encoder_lr=None, epoch_budget=None):
    cfg = json.loads((path / "config.json").read_text())
    model = cfg["model"].copy()
    schedule = (model.pop("freeze_encoder"), model.pop("freeze_encoder_epochs"))
    if (cfg["task"], model["type"], cfg["seed"], schedule) != (task, "atom_jepa", seed, MODES[mode]):
        raise ValueError("config disagrees with task, model, seed or adaptation mode")
    if encoder_lr is not None and model.pop("encoder_lr") != encoder_lr:
        raise ValueError(f"expected encoder_lr={encoder_lr:g}")

    metric = TASKS[task][0]
    history = [json.loads(line) for line in (path / "history.jsonl").read_text().splitlines()]
    epochs = cfg["train"]["epochs"]
    if epoch_budget is not None and epochs != epoch_budget:
        raise ValueError(f"expected a budget of {epoch_budget} epochs, found {epochs}")
    if epochs < 1 or [r["epoch"] for r in history] != list(range(1, epochs + 1)):
        raise ValueError(f"expected one validation record per epoch from 1 to {epochs}")
    curve = np.array([row[metric] for row in history], dtype=float)
    if not np.isfinite(curve).all():
        raise ValueError("nonfinite validation history")
    best = int(curve.argmin() if task == "regression" else curve.argmax())
    score = json.loads((path / "validation_metrics.json").read_text())[metric]
    if not np.isclose(score, curve[best], rtol=0, atol=1e-6):
        raise ValueError("saved validation score disagrees with the best epoch")
    if (path / "best.pt").stat().st_size == 0:
        raise ValueError("empty checkpoint")
    pred = pd.read_csv(path / "validation_predictions.csv")
    if pred.empty or not np.isfinite(pred[cfg["targets"]].to_numpy()).all():
        raise ValueError("missing or nonfinite validation predictions")

    fixed = {k: cfg[k] for k in ("train", "readout", "targets")}
    fixed.update(train_split=cfg["split_sha256"]["train"], val_split=cfg["split_sha256"]["val"])
    if encoder_lr is not None:
        # E2 compares runs from two experiments, including data preparation and package versions.
        variable = {"model", "seed", "output_dir", "training_seconds", "e3_epochs"}  # actual budget is in train
        fixed.update({k: v for k, v in cfg.items() if k not in variable})
    # Historical runs used constant LRs and predate the scheduler config keys.
    fixed["train"] = {"scheduler": "none", "plateau_factor": 0.5, "plateau_patience": 3, **cfg["train"]}
    if fixed["train"].get("loss", "auto") == "auto":
        fixed["train"]["loss"] = "mse" if task == "regression" else "bce"
    if epoch_budget is not None:
        fixed["train"].pop("epochs")
    signature = (fixed, model, tuple(pred["Molecule_Name"]), tuple(pred["SMILES"]))
    row = dict(task=task, mode=mode, seed=seed, metric=metric, score=score, best_epoch=best + 1,
               epochs=epochs, training_seconds=cfg.get("training_seconds"))
    return row, curve, signature


def audit(runs, batch):
    rows, curves, errors = [], {}, []
    for task in TASKS:
        root = runs / task / "atom_jepa" / "e1" / batch
        expected = {root / mode / f"seed_{seed}" for mode, seed in product(MODES, SEEDS)}
        extra = {p for p in root.glob("*/seed_*") if p.is_dir()} - expected
        errors.extend(f"unexpected run {p}" for p in sorted(extra))
        reference = None
        for mode, seed in product(MODES, SEEDS):
            path = root / mode / f"seed_{seed}"
            try:
                row, curve, signature = read_run(path, task, mode, seed)
                if reference is None:
                    reference = signature
                elif signature != reference:
                    raise ValueError("split, validation molecules or fixed configuration differs")
            except (OSError, KeyError, ValueError, TypeError) as exc:
                errors.append(f"{path}: {exc}")
                continue
            rows.append(row)
            curves[task, mode, seed] = curve
    if errors:
        raise ValueError("E1 audit failed\n" + "\n".join(errors))
    scores = pd.DataFrame(rows)
    scores["training_seconds"] = pd.to_numeric(scores["training_seconds"])
    return scores, curves


def paired_comparisons(scores, setting="mode", pairs=None, *, available_pairs=False):
    if pairs is None:
        pairs = list(combinations(MODES, 2))
    rows = []
    for task, group in scores.groupby("task", sort=False):
        paired = group.pivot(index="seed", columns=setting, values="score").loc[list(SEEDS)]
        family = []
        for first, second in pairs:
            differences = paired[first] - paired[second]
            if available_pairs:
                differences = differences.dropna()
                if len(differences) < 2:
                    raise ValueError(f"{task}: fewer than two matched seeds for {first} vs {second}")
            delta = differences.to_numpy()
            if task == "regression":
                delta = -delta
            advantage = delta.mean()
            se = stats.sem(delta)
            df = len(delta) - 1
            half = stats.t.ppf(0.975, df) * se
            p = 2 * stats.t.sf(abs(advantage / se), df) if se else float(advantage == 0)
            family.append(dict(task=task, first=first, second=second, n_pairs=len(delta),
                               advantage=advantage, ci_low=advantage-half, ci_high=advantage+half, p_raw=p))
        order = np.argsort([r["p_raw"] for r in family])
        previous = 0.0
        for rank, i in enumerate(order):
            previous = min(1.0, max(previous, (len(order) - rank) * family[i]["p_raw"]))
            family[i]["p_holm"] = previous
        rows.extend(family)
    return pd.DataFrame(rows)


def save_figure(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


def plot_results(out, scores, curves, contrasts, *, modes=MODES, labels=LABELS, setting="mode"):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), layout="constrained")
    for ax, (task, (_, metric)) in zip(axes, TASKS.items()):
        for idx, mode in enumerate(modes):
            matrix = np.stack([curves[task, mode, s] for s in SEEDS])
            epochs = np.arange(1, matrix.shape[1] + 1)
            band(ax, epochs, matrix, COLORS[idx], DASH[idx], labels[idx])
        ax.axvline(6, lw=0.8, ls=":", color="0.4")
        ax.set_xticks([1, *range(5, len(epochs) + 1, 5)])
        frame(ax, "Epoch", f"Validation {metric}", task.capitalize())
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    save_figure(fig, out, "validation_curves")

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.1), layout="constrained")
    for (left, right), (task, (_, metric)) in zip(axes, TASKS.items()):
        matrix = scores[scores.task == task].pivot(index="seed", columns=setting, values="score")[list(modes)]
        x = np.arange(len(modes))
        for row in matrix.to_numpy():
            left.plot(x, row, "o-", color="0.62", ms=3, lw=0.7)
        for i, col in enumerate(matrix):
            left.errorbar(i, matrix[col].mean(), yerr=matrix[col].std(), fmt="D",
                          color=COLORS[i], ms=5, capsize=4, zorder=3)
        left.set_xticks(x, labels)
        left.margins(x=0.15)
        frame(left, ylab=f"Validation {metric}", title=task.capitalize())
        comparison = contrasts[contrasts.task == task]
        y = np.arange(len(comparison))
        right.axvline(0, lw=0.8, ls=":", color="0.4")
        right.errorbar(comparison.advantage, y, fmt="o", color=C1, capsize=3, ms=5,
                       xerr=[comparison.advantage - comparison.ci_low, comparison.ci_high - comparison.advantage])
        names = dict(zip(modes, labels))
        right.set_yticks(y, [f"{names[r.first]} vs {names[r.second]}" for r in comparison.itertuples()])
        right.set_ylim(len(y) - 0.5, -0.5)
        frame(right, "Advantage of first mode", title="Paired differences (95% CI)")
    handles = [Line2D([], [], color="0.62", marker="o", lw=0.7, label="Same training seed"),
               Line2D([], [], color="0.2", marker="D", ls="", label="Mean ± 1 SD")]
    fig.legend(handles=handles, loc="outside upper center", ncol=2)
    save_figure(fig, out, "paired_comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--batch", help="E1 batch directory name (optional when only one exists)")
    parser.add_argument("--out", type=Path, help="default: part3/analysis/e1/<batch>")
    args = parser.parse_args()
    batch = args.batch
    if batch is None:
        batches = sorted({p.name for task in TASKS for p in
                          (args.runs / task / "atom_jepa" / "e1").glob("*") if p.is_dir()})
        if len(batches) != 1:
            parser.error(f"expected one E1 batch, found {batches}. Select one with --batch")
        batch = batches[0]
    try:
        scores, curves = audit(args.runs, batch)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    summary = scores.groupby(["task", "mode", "metric"], sort=False, as_index=False).agg(
        seeds=("seed", "size"), mean=("score", "mean"), sd=("score", "std"),
        timed_runs=("training_seconds", "count"), mean_training_seconds=("training_seconds", "mean"),
        sd_training_seconds=("training_seconds", "std"))
    contrasts = paired_comparisons(scores)
    out = args.out or PART3 / "analysis" / "e1" / batch
    out.mkdir(parents=True, exist_ok=True)
    for table, name in [(scores, "per_seed"), (summary, "summary"), (contrasts, "paired_comparisons")]:
        table.to_csv(out / f"{name}.csv", index=False)
    plot_results(out, scores, curves, contrasts)
    print(f"Verified {len(scores)}/30 runs and {scores.epochs.sum()} validation epochs in {batch}.")
    print(summary.to_string(index=False))
    print(f"Recorded training times: {scores.training_seconds.count()}/{len(scores)}. Results: {out}")


if __name__ == "__main__":
    main()
