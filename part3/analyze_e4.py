# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.7", "numpy", "pandas", "scipy"]
# ///
"""Audit all E4 arms and compare validation-selected checkpoints across paired seeds."""
import json

from analyze_e1 import (COLORS, PART3, REPO_ROOT, SEEDS, TASKS, band, frame,
                        paired_comparisons, read_run, save_figure)
from analyze_e4_b import read_evaluation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def audit(out):
    refs = pd.read_csv(out / "a_per_seed.csv").set_index(["task", "seed"])
    expected = pd.MultiIndex.from_product([list(TASKS), SEEDS], names=refs.index.names)
    if not refs.index.is_unique or set(refs.index) != set(expected):
        raise ValueError("Expected one E3 reference for each task and seed")
    runs = REPO_ROOT / "runs"
    rows, histories = [], []
    for task, (metric, _) in TASKS.items():
        budget = 20 if task == "regression" else 40
        signature = None
        for seed in SEEDS:
            ref = refs.loc[(task, seed)]
            a = runs / ref.source_run
            ca = json.loads((a / "config.json").read_text())
            ma = json.loads((a / "validation_metrics.json").read_text())
            pa = pd.read_csv(a / "validation_predictions.csv")
            ra, curve_a, fixed = read_run(a, task, "freeze5", seed, epoch_budget=budget)
            if ra["best_epoch"] != ref.best_epoch or fixed[0]["train"]["loss"] != ref.loss:
                raise ValueError(f"{a}: selected epoch or loss differs from E3")
            paths = {arm: runs / task / "atom_jepa/e4" / arm / f"seed_{seed}" for arm in ("B", "C")}
            b, bb = read_evaluation(paths["B"], "B", task, seed, ref, ca, pa, ma)
            c, bc = read_evaluation(paths["C"], "C", task, seed, ref, ca, pa, ma)
            current = (fixed, bc)
            if bb["val"] != bc["val"] or (signature is not None and current != signature):
                raise ValueError(f"{task}, seed {seed}: conformer banks, splits or fixed settings differ")
            signature = current
            rc, curve_c, _ = read_run(paths["C"], task, "freeze5", seed, epoch_budget=budget)
            for arm, score, epoch in (("A", ra["score"], ra["best_epoch"]),
                                      ("B", b, ra["best_epoch"]), ("C", c, rc["best_epoch"])):
                rows.append(dict(task=task, seed=seed, arm=arm, metric=metric, score=score,
                                 best_epoch=epoch, source_run=ref.source_run if arm == "A" else
                                 paths[arm].relative_to(runs).as_posix()))
            for arm, curve in (("A", curve_a), ("C", curve_c)):
                histories.extend(dict(task=task, seed=seed, arm=arm, metric=metric, epoch=i, score=v)
                                 for i, v in enumerate(curve, 1))
    return pd.DataFrame(rows), pd.DataFrame(histories)


def plot(out, scores, history):
    comparison, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), layout="constrained")
    curves, panels = plt.subplots(2, 3, figsize=(10.5, 6), sharey="row", layout="constrained")
    for ax, row, (task, (_, label)) in zip(axes, panels, TASKS.items()):
        subset = scores[scores.task == task]
        paired = subset.pivot(index="seed", columns="arm", values="score")[["A", "B", "C"]]
        for seed, values in paired.iterrows():
            ax.plot(range(3), values, "o-", lw=1.2, ms=4, label=str(seed))
        ax.set_xticks(range(3), ["A", "B", "C"])
        frame(ax, ylab=label, title=task.capitalize())
        for i, arm in enumerate(("A", "C")):
            records = history[(history.task == task) & (history.arm == arm)]
            matrix = records.pivot(index="seed", columns="epoch", values="score")
            for seed, values in matrix.iterrows():
                row[i].plot(matrix.columns, values, lw=1, label=str(seed))
            frame(row[i], "Epoch", label if i == 0 else None, f"{task.capitalize()} · {arm}")
            band(row[2], matrix.columns, matrix.to_numpy(), COLORS[i], ["-", "--"][i], arm)
        frame(row[2], "Epoch", title="Mean ± 1 SD")
        row[2].legend()
    for fig, ax in ((comparison, axes[0]), (curves, panels[0, 0])):
        fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=5, title="Training seed")
    save_figure(comparison, out, "abc_paired_seeds")
    save_figure(curves, out, "ac_validation_curves")


def main():
    out = PART3 / "analysis/e4"
    scores, history = audit(out)
    summary = scores.groupby(["task", "metric", "arm"]).score.agg(["count", "mean", "std"])
    tests = paired_comparisons(scores, setting="arm", pairs=[("B", "A"), ("C", "B"), ("C", "A")])
    scores.to_csv(out / "abc_per_seed.csv", index=False)
    summary.to_csv(out / "abc_summary.csv")
    tests.to_csv(out / "abc_paired_tests.csv", index=False)
    history.to_csv(out / "ac_validation_curves.csv", index=False)
    plot(out, scores, history)
    print(summary.to_string(), tests.to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
