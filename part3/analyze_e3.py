#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.7", "numpy", "pandas", "scipy"]
# ///
"""Compare E3 losses on validation, using completed runs and seed-matched differences."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_e1 import (COLORS, DASH, PART3, REPO_ROOT, SEEDS, TASKS, band, frame,
                        paired_comparisons, read_run, save_figure)
from analyze_e2 import REFERENCE, select_batch
from analyze_e2_3 import BUDGET, encoder_rates
from part4.chemberta.miguel.figures.make_figures import C4
import matplotlib.pyplot as plt


LOSSES = {"regression": {"mse": "MSE", "mae": "MAE", "huber": "Huber"},
          "classification": {"bce": "BCE", "weighted_bce": "Weighted BCE", "focal": "Focal"}}


def audit(runs, batch, e1, epochs_batch):
    rows, curves = [], {}
    for task, losses in LOSSES.items():
        root = runs / task / "atom_jepa"
        baseline = (root / "e1" / e1 / "freeze5" if task == "regression" else
                    root / "e2" / epochs_batch / "epochs_40")
        reference = None
        for loss in losses:
            folder = root / "e3" / batch / f"loss_{loss}"
            if loss in ("mse", "bce") and not folder.exists():
                folder = baseline
            for seed in SEEDS:
                path = folder / f"seed_{seed}"
                provenance = dict(task=task, loss=loss, seed=seed, source_run=path.relative_to(runs).as_posix())
                if (loss, seed) == ("huber", 44) and not (path / "validation_predictions.csv").is_file():
                    history = path / "history.jsonl"
                    observed = len(history.read_text().splitlines()) if history.exists() else 0
                    rows.append(dict(**provenance, status="pending", observed_epochs=observed, epochs=BUDGET[task]))
                    continue
                try:
                    row, curve, signature = read_run(path, task, "freeze5", seed, encoder_lr=REFERENCE,
                                                     epoch_budget=BUDGET[task])
                    fixed, model, _, _ = signature
                    if fixed["train"].pop("loss") != loss:
                        raise ValueError(f"expected loss {loss}")
                    if fixed["train"]["scheduler"] != "none" or model["readout_lr"] != 1e-3:
                        raise ValueError("configuration disagrees with E2 selection")
                    if reference is None:
                        reference = signature
                    elif reference != signature:
                        raise ValueError("fixed config, split or validation molecules differ")
                    encoder_rates(path, task, "none", curve)
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}: {exc}") from exc
                row.update(provenance, status="complete", observed_epochs=len(curve))
                rows.append(row)
                curves[task, loss, seed] = curve
    return pd.DataFrame(rows), curves


def plot(out, scores, curves):
    seed_fig, seed_axes = plt.subplots(2, 3, figsize=(10, 5.2), sharey="row", layout="constrained")
    mean_fig, mean_axes = plt.subplots(1, 2, figsize=(8.2, 3.4), layout="constrained")
    cmp_fig, cmp_axes = plt.subplots(1, 2, figsize=(8.2, 3.4), layout="constrained")
    for task, panels, avg, cmp in zip(TASKS, seed_axes, mean_axes, cmp_axes):
        losses = LOSSES[task]
        metric = TASKS[task][1]
        epochs = np.arange(1, BUDGET[task] + 1)
        paired = scores[scores.task == task].pivot(index="seed", columns="loss", values="score")[list(losses)]
        x = np.arange(len(losses))
        for row in paired.to_numpy():
            cmp.plot(x, row, "o-", color="0.62", lw=0.8, ms=3)
        for i, (loss, label) in enumerate(losses.items()):
            ax = panels[i]
            matrix = []
            for seed, color, style in zip(SEEDS, [*COLORS, C4, "#724597"], [*DASH, (0, (8, 2))], strict=True):
                if (task, loss, seed) in curves:
                    curve = curves[task, loss, seed]
                    matrix.append(curve)
                    ax.plot(epochs, curve, color=color, ls=style, lw=1.1, label=f"Seed {seed}")
            legend = f"{label} (n={len(matrix)})"
            frame(ax, "Epoch", metric if i == 0 else None, f"{task.capitalize()} · {legend}")
            ax.axvline(6, color="0.5", ls=":", lw=0.8)
            band(avg, epochs, np.stack(matrix), COLORS[i], DASH[i], legend)
            cmp.errorbar(i, paired[loss].mean(), yerr=paired[loss].std(), fmt="D", color=COLORS[i], capsize=4)
        avg.axvline(6, color="0.5", ls=":", lw=0.8)
        avg.legend()
        frame(avg, "Epoch", metric, task.capitalize())
        cmp.set_xticks(x, [f"{losses[k]}\n(n={paired[k].count()})" for k in losses])
        cmp.margins(x=0.15)
        frame(cmp, ylab=metric, title=task.capitalize())
    seed_fig.legend(*seed_axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=5)
    cmp_fig.suptitle("Validation-selected checkpoints · paired seeds and mean ± 1 SD")
    save_figure(seed_fig, out, "validation_by_seed")
    save_figure(mean_fig, out, "validation_curves")
    save_figure(cmp_fig, out, "paired_comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--e3-batch")
    parser.add_argument("--e1-batch", help="MSE reference")
    parser.add_argument("--epochs-batch", help="BCE reference")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        batch = select_batch(args.runs, "e3", args.e3_batch, group="loss_*")
        e1 = select_batch(args.runs, "e1", args.e1_batch)
        epochs = select_batch(args.runs, "e2", args.epochs_batch, group="epochs_40")
        runs, curves = audit(args.runs, batch, e1, epochs)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    scores = runs[runs.status == "complete"]
    summary = scores.groupby(["task", "loss", "metric"], sort=False, as_index=False).agg(
        seeds=("seed", "size"), mean=("score", "mean"), sd=("score", "std"))
    tests = pd.concat([paired_comparisons(scores[scores.task == task], setting="loss",
                                          pairs=list(combinations(losses, 2)), available_pairs=True)
                       for task, losses in LOSSES.items()], ignore_index=True)
    out = args.out or PART3 / "analysis" / "e3" / batch
    out.mkdir(parents=True, exist_ok=True)
    for name, table in [("per_seed", runs), ("summary", summary), ("paired_comparisons", tests)]:
        table.to_csv(out / f"{name}.csv", index=False)
    plot(out, scores, curves)
    print(f"{len(scores)}/{len(runs)} complete. Results: {out}")
    print(summary.to_string(index=False))
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
