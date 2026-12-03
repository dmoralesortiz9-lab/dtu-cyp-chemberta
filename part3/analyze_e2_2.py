#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.7", "numpy", "pandas", "scipy"]
# ///
"""Compare stopping at 20, 30 or 40 epochs on the same classification trajectories.

Each budget selects the earliest maximum validation MCC observed by that epoch.
The separate E1 vs E2.2 comparison uses the original validation-selected runs.
"""
import argparse
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from analyze_e1 import COLORS, DASH, PART3, REPO_ROOT, SEEDS, frame, paired_comparisons, read_run, save_figure
from analyze_e2 import REFERENCE, select_batch
from part4.chemberta.miguel.figures.make_figures import C4
import matplotlib.pyplot as plt

BUDGETS = (20, 30, 40)

def audit(runs, e1_batch, e2_batch):
    root = runs / "classification" / "atom_jepa"
    folders = {20: root / "e1" / e1_batch / "freeze5", 40: root / "e2" / e2_batch / "epochs_40"}
    rows, curves = [], {}
    reference = None
    for budget, folder in folders.items():
        expected = {f"seed_{seed}" for seed in SEEDS}
        found = {p.name for p in folder.glob("seed_*") if p.is_dir()}
        if found != expected:
            raise ValueError(f"{folder}: missing {sorted(expected-found)}, unexpected {sorted(found-expected)}")
        for seed in SEEDS:
            path = folder / f"seed_{seed}"
            try:
                row, curve, signature = read_run(path, "classification", "freeze5", seed,
                                                 encoder_lr=REFERENCE, epoch_budget=budget)
                if reference is None:
                    reference = signature
                elif signature != reference:
                    raise ValueError("fixed configuration, splits or validation molecules differ")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
            row.update(encoder_lr=REFERENCE, source_run=path.relative_to(runs).as_posix())
            rows.append(row)
            curves[budget, seed] = curve
    return pd.DataFrame(rows), curves


def budget_results(runs, curves):
    rows, gains = [], []
    for run in runs[runs.epochs == 40].itertuples():
        curve = curves[40, run.seed]
        for budget in BUDGETS:
            best = int(curve[:budget].argmax())
            rows.append(dict(task=run.task, seed=run.seed, epochs=budget, trained_epochs=run.epochs,
                             metric=run.metric, score=curve[best], best_epoch=best + 1,
                             source_run=run.source_run))
    scores = pd.DataFrame(rows)
    paired = scores.pivot(index="seed", columns="epochs", values="score")
    for start, stop in combinations(BUDGETS, 2):
        diff = paired[stop] - paired[start]
        gains.append(dict(from_epochs=start, to_epochs=stop, extra_epochs=stop-start,
                          mean_mcc_gain=diff.mean(), sd_mcc_gain=diff.std(),
                          seeds_improved=int((diff > 0).sum()), seeds_tied=int((diff == 0).sum())))
    return scores, pd.DataFrame(gains)


def plot_results(out, scores, summary, curves):
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    colors = [*COLORS, C4, "#724597"]
    styles = [*DASH, (0, (8, 2))]
    for seed, color, style in zip(SEEDS, colors, styles, strict=True):
        curve = curves[40, seed]
        ax.plot(np.arange(1, len(curve) + 1), curve, color=color, ls=style, label=f"Seed {seed}")
    for budget in BUDGETS:
        ax.axvline(budget, color="0.5", ls=":", lw=0.8, zorder=0)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30, 35, 40])
    frame(ax, "Epoch", "Validation macro-MCC ↑", "Classification")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=len(SEEDS))
    save_figure(fig, out, "validation_curves")

    fig, ax = plt.subplots(figsize=(4.6, 3.3), layout="constrained")
    paired = scores.pivot(index="seed", columns="epochs", values="score")
    for row in paired[list(BUDGETS)].to_numpy():
        ax.plot(BUDGETS, row, "o-", ms=3, lw=0.9, color="0.57")
    for i, row in enumerate(summary.itertuples()):
        ax.errorbar(row.epochs, row.mean, yerr=row.sd, fmt="D", color=COLORS[i], capsize=4, zorder=3,
                    label="Mean ± 1 SD" if i == 0 else None)
    ax.set_xticks(BUDGETS)
    frame(ax, "Stopping epoch", "Best validation mean MCC ↑", "Classification · paired seeds")
    ax.legend()
    save_figure(fig, out, "paired_comparison")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--e1-batch", help="E1 freeze5 reference batch")
    parser.add_argument("--e2-batch", help="E2 batch containing epochs_40")
    parser.add_argument("--out", type=Path, help="default: part3/analysis/e2/<40-epoch batch>")
    args = parser.parse_args()
    try:
        e1 = select_batch(args.runs, "e1", args.e1_batch)
        e2 = select_batch(args.runs, "e2", args.e2_batch, group="epochs_40")
        runs, curves = audit(args.runs, e1, e2)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")
    scores, gains = budget_results(runs, curves)
    summary = scores.groupby(["task", "epochs", "metric"], as_index=False).agg(
        seeds=("seed", "size"), mean=("score", "mean"), sd=("score", "std"))
    tests = paired_comparisons(runs, setting="epochs", pairs=[(40, 20)]).rename(
        columns={"first": "candidate_epochs", "second": "reference_epochs"})
    tests.insert(1, "comparison", "E2.2 40 vs separate E1 20")
    out = args.out or PART3 / "analysis" / "e2" / e2
    out.mkdir(parents=True, exist_ok=True)
    for table, name in [(scores, "per_seed"), (summary, "summary"), (gains, "budget_gains"),
                        (tests, "paired_comparisons")]:
        table.to_csv(out / f"{name}.csv", index=False)
    plot_results(out, scores, summary, curves)
    print(f"Verified {len(runs)}/10 runs and {runs.epochs.sum()} validation epochs. Results: {out}")
    print(summary.to_string(index=False))
    print(gains.to_string(index=False))
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
