
import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_csv(csv_path: Path, task: str, output_path: Path) -> None:

    print(f"Reading {csv_path}...")

    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if task == "classification":
        validation_col = "validation_macro_MCC"
        test_col = "test_macro_MCC"
        metric_label = "Macro MCC"
        direction = "higher is better"
    else:
        validation_col = "validation_macro_ST_RAE"
        test_col = "test_macro_ST_RAE"
        metric_label = "Macro ST-RAE"
        direction = "lower is better"

    required = {
        "hyperparameter",
        "value",
        validation_col,
        test_col
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {csv_path}: {sorted(missing)}"
        )

    parameters = list(dict.fromkeys(df["hyperparameter"].astype(str)))

    if not parameters:
        raise ValueError(f"No results found in {csv_path}")

    ncols = min(3, len(parameters))
    nrows = math.ceil(len(parameters) / ncols)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5 * ncols, 3.8 * nrows),
        squeeze=False
    )

    for ax, parameter in zip(axes.ravel(), parameters):

        subset = df[
            df["hyperparameter"].astype(str) == parameter
        ].copy()

        subset["numeric_value"] = pd.to_numeric(
            subset["value"],
            errors="coerce"
        )

        if subset["numeric_value"].notna().all():

            subset = subset.sort_values("numeric_value")
            x = subset["numeric_value"]

            ax.plot(
                x,
                subset[validation_col],
                marker="o",
                label="Validation"
            )

            ax.plot(
                x,
                subset[test_col],
                marker="s",
                label="Test"
            )

        else:

            x = range(len(subset))

            ax.plot(
                x,
                subset[validation_col],
                marker="o",
                label="Validation"
            )

            ax.plot(
                x,
                subset[test_col],
                marker="s",
                label="Test"
            )

            ax.set_xticks(list(x))
            ax.set_xticklabels(
                subset["value"],
                rotation=35,
                ha="right"
            )

        ax.set_title(parameter)
        ax.set_xlabel("Parameter value")
        ax.set_ylabel(metric_label)
        ax.grid(True, alpha=0.3)
        ax.legend()

    for ax in axes.ravel()[len(parameters):]:
        ax.remove()

    fig.suptitle(
        f"{task.capitalize()} hyperparameter sweeps ({direction})"
    )

    fig.tight_layout()

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save PNG only
    fig.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
        format="png"
    )

    plt.close(fig)

    print(f"PNG generated: {output_path}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--classification-csv",
        type=Path,
        default=Path("results_csv/classification.csv")
    )

    parser.add_argument(
        "--regression-csv",
        type=Path,
        default=Path("results_csv/regression.csv")
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("figures")
    )

    args = parser.parse_args()

    print("Generating hyperparameter sweep figures...")

    plot_csv(
        args.classification_csv,
        "classification",
        args.output_dir / "classification_sweep_panels.png"
    )

    plot_csv(
        args.regression_csv,
        "regression",
        args.output_dir / "regression_sweep_panels.png"
    )

    print("All figures generated successfully!")


if __name__ == "__main__":
    main()
