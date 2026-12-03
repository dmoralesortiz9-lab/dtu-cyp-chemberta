# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib>=3.7", "numpy", "pandas", "scipy"]
# ///
"""Compare A and B on validation using the same checkpoint for each paired seed."""
import json
import re

from analyze_e1 import PART3, REPO_ROOT, SEEDS, TASKS, frame, paired_comparisons, save_figure
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def read_evaluation(path, arm, task, seed, ref, ca, pa, ma):
    cfg = json.loads((path / "config.json").read_text())
    splits = ["val", "train"] if arm == "C" else ["val"]
    expected = dict(task=task, seed=seed, arm=arm, skip_test=True, validation_conformers=10,
                    e3_reference=ref.source_run, e3_best_epoch=int(ref.best_epoch),
                    targets=ca["targets"], model={**ca["model"], "e4_seed": seed},
                    readout=ca["readout"], train={**ca["train"], "loss": ref.loss},
                    split_sha256={s: ca["split_sha256"][s] for s in splits})
    bank = cfg["conformer_bank_sha256"]
    if (any(cfg[k] != v for k, v in expected.items()) or set(bank) != set(splits)
            or not all(re.fullmatch("[0-9a-f]{64}", digest) for digest in bank.values())):
        raise ValueError(f"{path}: inconsistent checkpoint reference, configuration, split or conformer bank")
    targets = ca["targets"]
    ids = ["Molecule_Name", "SMILES"]
    pb = pd.read_csv(path / "validation_predictions.csv")
    pred = pb[targets].to_numpy()
    if (not pa[ids].equals(pb[ids]) or not pb.Molecule_Name.is_unique
            or len(pb) != ca["preparation"]["counts"][task]["val"] or not np.isfinite(pred).all()
            or (task == "classification" and ((pred < 0) | (pred > 1)).any())):
        raise ValueError(f"{path}: incomplete or mismatched predictions")
    mb = json.loads((path / "validation_metrics.json").read_text())
    metric = TASKS[task][0]
    endpoint = metric.removeprefix("macro_")
    if (not np.isclose(ma[metric], ref.score) or any(mb[t]["n"] != ma[t]["n"] for t in targets)
            or not np.isclose(mb[metric], np.mean([mb[t][endpoint] for t in targets]))):
        raise ValueError(f"{path}: inconsistent validation metrics")
    return mb[metric], bank


def main():
    out = PART3 / "analysis/e4"
    runs = REPO_ROOT / "runs"
    refs = pd.read_csv(out / "a_per_seed.csv").set_index(["task", "seed"])
    if not refs.index.is_unique:
        raise ValueError("Duplicate E4 A reference for a task and seed")
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.5), layout="constrained")
    for ax, (task, (metric, label)) in zip(axes, TASKS.items()):
        fingerprint = None
        for seed in SEEDS:
            ref = refs.loc[(task, seed)]
            a = runs / ref.source_run
            b = runs / task / "atom_jepa/e4/B" / f"seed_{seed}"
            ca = json.loads((a / "config.json").read_text())
            pa = pd.read_csv(a / "validation_predictions.csv")
            ma = json.loads((a / "validation_metrics.json").read_text())
            score, bank = read_evaluation(b, "B", task, seed, ref, ca, pa, ma)
            signature = (bank["val"], ca["split_sha256"]["val"])
            if fingerprint is not None and fingerprint != signature:
                raise ValueError(f"{b}: split or conformer bank differs across seeds")
            fingerprint = signature
            rows.append(dict(task=task, metric=metric, seed=seed, A=ma[metric], B=score))
            ax.plot([0, 1], [ma[metric], score], "o-", lw=1.3, ms=4, label=str(seed))
        ax.set_xticks([0, 1], ["A · 1 conformer", "B · 10 conformers"])
        ax.margins(x=.18)
        frame(ax, ylab=label, title=task.capitalize())
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5, title="Training seed")
    scores = pd.DataFrame(rows)
    long = scores.melt(id_vars=["task", "metric", "seed"], var_name="arm", value_name="score")
    stats = paired_comparisons(long, setting="arm", pairs=[("B", "A")])
    summary = long.groupby(["task", "metric", "arm"]).score.agg(["mean", "std"]).reset_index()
    scores["advantage_B"] = (scores.B - scores.A) * np.where(scores.task == "regression", -1, 1)
    scores.to_csv(out / "ab_per_seed.csv", index=False)
    summary.to_csv(out / "ab_summary.csv", index=False)
    stats.to_csv(out / "ab_paired_tests.csv", index=False)
    save_figure(fig, out, "ab_paired_seeds")
    print(summary.to_string(index=False), stats.to_string(index=False), scores.to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
