#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.7", "numpy", "pandas", "scipy"]
# ///
"""Compare encoder LR schedulers on validation at matched, task-specific budgets."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_e1 import (COLORS, DASH, PART3, REPO_ROOT, SEEDS, TASKS, frame,
                        paired_comparisons, plot_results, read_run, save_figure)
from analyze_e2 import REFERENCE, select_batch
from part4.chemberta.miguel.figures.make_figures import C4
import matplotlib.pyplot as plt


SCHEDULES = {"none": "Constant", "cosine": "Cosine", "plateau": "Plateau"}
BUDGET = {"regression": 20, "classification": 40}


def encoder_rates(path, task, schedule, scores):
    """Verify logged rates against the freeze5 schedule; identify legacy references explicitly."""
    history = [json.loads(line) for line in (path / "history.jsonl").read_text().splitlines()]
    active = len(scores) - 5
    expected = np.zeros(len(scores))
    expected[5:] = REFERENCE
    if schedule == "cosine":
        expected[5:] *= (1 + np.cos(np.pi * np.arange(active) / active)) / 2
    elif schedule == "plateau":
        # PyTorch's default relative threshold. Each validation step sets the next epoch's LR.
        best, bad, lr = None, 0, REFERENCE
        for i in range(5, len(scores)):
            expected[i] = lr
            better = best is None or (scores[i] < best * (1 - 1e-4) if task == "regression"
                                      else scores[i] > best * (1 + 1e-4))
            if better:
                best, bad = scores[i], 0
            else:
                bad += 1
                if bad > 3:
                    if lr - lr * 0.5 > 1e-8:
                        lr *= 0.5
                    bad = 0
    if schedule == "none" and all("encoder_lr" not in r and "readout_lr" not in r for r in history):
        return expected, "config"
    rates = np.array([r["encoder_lr"] for r in history])
    if not np.allclose(rates, expected, rtol=1e-8, atol=1e-15):
        raise ValueError("logged encoder LR disagrees with the configured schedule")
    if any(r["readout_lr"] != 0.001 for r in history):
        raise ValueError("readout LR differs from 1e-3")
    return rates, "history"


def audit(runs, batch, e1_batch, epochs_batch):
    rows, curves = [], {}
    for task in TASKS:
        root = runs / task / "atom_jepa"
        constant = (root / "e1" / e1_batch / "freeze5" if task == "regression" else
                    root / "e2" / epochs_batch / "epochs_40")
        reference = None
        for schedule in SCHEDULES:
            folder = constant if schedule == "none" else root / "e2" / batch / f"scheduler_{schedule}"
            if {p.name for p in folder.glob("seed_*") if p.is_dir()} != {f"seed_{s}" for s in SEEDS}:
                raise ValueError(f"{folder}: expected exactly seeds 42–46")
            for seed in SEEDS:
                path = folder / f"seed_{seed}"
                try:
                    row, curve, signature = read_run(path, task, "freeze5", seed, encoder_lr=REFERENCE,
                                                     epoch_budget=BUDGET[task])
                    fixed, model, _, _ = signature
                    train = fixed["train"]
                    if train.pop("scheduler") != schedule or model["readout_lr"] != 0.001:
                        raise ValueError("unexpected scheduler or readout LR")
                    if (train["plateau_factor"], train["plateau_patience"]) != (0.5, 3):
                        raise ValueError("unexpected plateau settings")
                    if reference is None:
                        reference = signature
                    elif reference != signature:
                        raise ValueError("fixed config, split or validation molecules differ")
                    rates, source = encoder_rates(path, task, schedule, curve)
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                row.update(scheduler=schedule, initial_encoder_lr=REFERENCE, final_encoder_lr=rates[-1],
                           encoder_lr_at_best=rates[row["best_epoch"] - 1],
                           lr_reductions=int((np.diff(rates) < 0).sum()), lr_source=source,
                           source_run=path.relative_to(runs).as_posix())
                rows.append(row)
                curves[task, schedule, seed] = curve
    return pd.DataFrame(rows), curves


def plot_seeds(out, curves):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharey="row", layout="constrained")
    colors, styles = [*COLORS, C4, "#724597"], [*DASH, (0, (8, 2))]
    for row, (task, (_, metric)) in zip(axes, TASKS.items()):
        epochs = np.arange(1, BUDGET[task] + 1)
        for ax, (schedule, label) in zip(row, SCHEDULES.items()):
            for seed, color, style in zip(SEEDS, colors, styles, strict=True):
                ax.plot(epochs, curves[task, schedule, seed], color=color, ls=style, lw=1.1, label=f"Seed {seed}")
            ax.axvline(6, color="0.5", ls=":", lw=0.8, zorder=0)
            frame(ax, "Epoch", metric if ax is row[0] else None, f"{task.capitalize()} · {label}")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=5)
    save_figure(fig, out, "validation_by_seed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--e2-batch", help="scheduler batch")
    parser.add_argument("--e1-batch", help="20-epoch regression reference")
    parser.add_argument("--epochs-batch", help="40-epoch classification reference")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        batch = select_batch(args.runs, "e2", args.e2_batch, group="scheduler_*")
        e1 = select_batch(args.runs, "e1", args.e1_batch)
        epochs = select_batch(args.runs, "e2", args.epochs_batch, group="epochs_40")
        scores, curves = audit(args.runs, batch, e1, epochs)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    summary = scores.groupby(["task", "scheduler", "epochs", "metric"], sort=False, as_index=False).agg(
        seeds=("seed", "size"), mean=("score", "mean"), sd=("score", "std"))
    summary["best_mean"] = False
    for task, group in summary.groupby("task"):
        best = group["mean"].min() if task == "regression" else group["mean"].max()
        summary.loc[group.index, "best_mean"] = group["mean"].eq(best)
    tests = paired_comparisons(scores, setting="scheduler", pairs=list(combinations(SCHEDULES, 2)))
    out = args.out or PART3 / "analysis" / "e2" / batch
    out.mkdir(parents=True, exist_ok=True)
    for name, table in [("per_seed", scores), ("summary", summary), ("paired_comparisons", tests)]:
        table.to_csv(out / f"{name}.csv", index=False)
    plot_results(out, scores, curves, tests, modes=SCHEDULES, labels=list(SCHEDULES.values()), setting="scheduler")
    plot_seeds(out, curves)
    print(f"Verified {len(scores)}/30 runs and {scores.epochs.sum()} validation epochs. Results: {out}")
    print(summary.to_string(index=False))
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
