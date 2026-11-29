#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.7", "numpy", "pandas", "scipy"]
# ///
"""Compare validation-selected Atom-JEPA checkpoints across five encoder learning rates.

All runs use the E1 freeze5 schedule. The 1e-5 reference comes from E1.
Positive paired advantages favour the candidate over the reference. Confidence
intervals are pointwise. Holm adjustment covers four two-sided tests per task.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_e1 import (
    COLORS, DASH, PART3, REPO_ROOT, SEEDS, TASKS, band, frame,
    paired_comparisons, read_run, save_figure,
)
from part4.chemberta.miguel.figures.make_figures import C4
import matplotlib.pyplot as plt


RATES = {"1e-6": 1e-6, "1e-5": 1e-5, "3e-5": 3e-5, "1e-4": 1e-4, "1e-3": 1e-3}
REFERENCE = 1e-5


def select_batch(runs, experiment, batch, group=None):
    if batch is not None:
        return batch
    group = group or ("lr_*" if experiment == "e2" else "freeze5")
    batches = sorted({p.parent.name for task in TASKS for p in
                      (runs / task / "atom_jepa" / experiment).glob(f"*/{group}") if p.is_dir()})
    if len(batches) != 1:
        raise ValueError(f"Expected one {experiment.upper()} batch, found {batches}. Use --{experiment}-batch.")
    return batches[0]


def audit(runs, e1_batch, e2_batch):
    rows, curves, errors = [], {}, []
    for task in TASKS:
        root = runs / task / "atom_jepa"
        e2 = root / "e2" / e2_batch
        reference = root / "e1" / e1_batch / "freeze5"
        expected = {e2 / f"lr_{tag}" / f"seed_{seed}" for tag, seed in product(RATES, SEEDS)
                    if RATES[tag] != REFERENCE}
        expected.update(reference / f"seed_{seed}" for seed in SEEDS)
        found = set(e2.glob("*/seed_*")) | set(reference.glob("seed_*"))
        errors.extend(f"Unexpected run {p}" for p in sorted(found - expected))
        fixed = None
        for tag, rate in RATES.items():
            folder = reference if rate == REFERENCE else e2 / f"lr_{tag}"
            for seed in SEEDS:
                path = folder / f"seed_{seed}"
                try:
                    row, curve, signature = read_run(path, task, "freeze5", seed, encoder_lr=rate)
                    if fixed is None:
                        fixed = signature
                    elif signature != fixed:
                        raise ValueError("fixed configuration, split or validation molecules differ across runs")
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    errors.append(f"{path}: {exc}")
                    continue
                row.update(encoder_lr=rate, source_run=path.relative_to(runs).as_posix())
                rows.append(row)
                curves[task, rate, seed] = curve
    if errors:
        raise ValueError("E2 audit failed\n" + "\n".join(errors))
    return pd.DataFrame(rows), curves


def plot_results(out, summary, curves):
    perf, perf_axes = plt.subplots(1, 2, figsize=(7.6, 3.25), layout="constrained")
    hist, hist_axes = plt.subplots(1, 2, figsize=(8.2, 3.35), layout="constrained")
    colors = [*COLORS, C4, "#724597"]
    styles = [*DASH, (0, (7, 2, 2, 2, 2, 2))]
    for perf_ax, hist_ax, (task, (_, metric)) in zip(perf_axes, hist_axes, TASKS.items()):
        group = summary[summary.task == task].set_index("encoder_lr").loc[list(RATES.values())]
        perf_ax.set_xscale("log")
        perf_ax.errorbar(group.index, group["mean"], yerr=group.sd, color=COLORS[0],
                         fmt="o-", ms=4, capsize=3, label="Mean ± 1 SD")
        perf_ax.plot(REFERENCE, group.loc[REFERENCE, "mean"], "D", color=COLORS[1], label="E1 reference")
        perf_ax.set_xticks(list(RATES.values()), labels=list(RATES))
        frame(perf_ax, "Encoder learning rate", f"Validation {metric}", task.capitalize())

        for (tag, rate), color, style in zip(RATES.items(), colors, styles):
            matrix = np.stack([curves[task, rate, seed] for seed in SEEDS])
            epochs = np.arange(1, matrix.shape[1] + 1)
            band(hist_ax, epochs, matrix, color, style, tag + (" (E1)" if rate == REFERENCE else ""))
        hist_ax.axvline(6, lw=0.8, ls=":", color="0.4")
        hist_ax.set_xticks([1, *range(5, len(epochs) + 1, 5)])
        frame(hist_ax, "Epoch", f"Validation {metric}", task.capitalize())
    perf.legend(*perf_axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=2)
    hist.legend(*hist_axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5)
    save_figure(perf, out, "performance_vs_lr")
    save_figure(hist, out, "validation_curves")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument("--e1-batch", help="reference batch (default: sole E1 batch)")
    parser.add_argument("--e2-batch", help="candidate batch (default: sole encoder-LR batch)")
    parser.add_argument("--out", type=Path, help="default: part3/analysis/e2/<E2 batch>")
    args = parser.parse_args()
    try:
        e1 = select_batch(args.runs, "e1", args.e1_batch)
        e2 = select_batch(args.runs, "e2", args.e2_batch)
        scores, curves = audit(args.runs, e1, e2)
    except ValueError as exc:
        parser.exit(1, f"{exc}\n")

    summary = scores.groupby(["task", "encoder_lr", "metric"], sort=False, as_index=False).agg(
        seeds=("seed", "size"), mean=("score", "mean"), sd=("score", "std"))
    summary["best_mean"] = False
    for task, group in summary.groupby("task"):
        best = group["mean"].min() if task == "regression" else group["mean"].max()
        summary.loc[group.index, "best_mean"] = group["mean"].eq(best)
    pairs = [(rate, REFERENCE) for rate in RATES.values() if rate != REFERENCE]
    tests = paired_comparisons(scores, setting="encoder_lr", pairs=pairs).rename(
        columns={"first": "candidate_lr", "second": "reference_lr"})
    tests["significant_holm_0_05"] = tests.p_holm < 0.05

    out = args.out or PART3 / "analysis" / "e2" / e2
    out.mkdir(parents=True, exist_ok=True)
    for table, name in [(scores, "per_seed"), (summary, "summary"), (tests, "paired_comparisons")]:
        table.to_csv(out / f"{name}.csv", index=False)
    plot_results(out, summary, curves)
    print(f"Verified {len(scores)}/50 runs (10 from E1 {e1}, 40 from E2 {e2}). Results: {out}")
    print(summary.to_string(index=False))
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
