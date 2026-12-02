"""Car Fuel Efficiency Analysis: Seaborn MPG dataset."""
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

OUT = Path(__file__).resolve().parent / "car_fuel_analysis_output"


def load_data():
    """Load built-in MPG data or a local mpg.csv file."""
    local = Path(__file__).resolve().parent / "mpg.csv"
    try:
        return pd.read_csv(local) if local.exists() else sns.load_dataset("mpg")
    except Exception as exc:
        raise RuntimeError(
            "Dataset unavailable; check internet or place "
            "mpg.csv beside this script."
        ) from exc


def clean_data(df):
    """Fill missing horsepower with median and remove rows missing key data."""
    data = df.copy()
    data["horsepower"] = pd.to_numeric(data["horsepower"], errors="coerce")
    missing_hp = int(data["horsepower"].isna().sum())
    data["horsepower"] = data["horsepower"].fillna(
        np.nanmedian(data["horsepower"].to_numpy())
    )
    data = data.dropna(
        subset=["mpg", "weight", "cylinders", "origin", "model_year"]
    )
    return data, missing_hp


def summaries(data):
    """Return average MPG groups in a dictionary."""
    return {
        "origin": data.groupby("origin", as_index=False)["mpg"].mean()
        .sort_values("mpg", ascending=False),
        "cylinders": data.groupby("cylinders", as_index=False)["mpg"].mean()
        .sort_values("cylinders"),
        "year": data.groupby("model_year", as_index=False)["mpg"].mean()
        .sort_values("model_year"),
    }


def make_charts(data, groups):
    """Save four labelled comparison charts and one model-year trend chart."""
    OUT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    for key, xlabel in [("origin", "Origin"), ("cylinders", "Cylinders")]:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(
            data=groups[key], x=key, y="mpg", color="#517CA6", ax=ax
        )
        ax.set(
            title=f"Average MPG by {xlabel}",
            xlabel=xlabel,
            ylabel="Average MPG",
        )
        fig.tight_layout()
        fig.savefig(OUT / f"mpg_by_{key}.png", dpi=150)
        plt.close(fig)

    for field in ["weight", "horsepower"]:
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.scatterplot(data=data, x=field, y="mpg", hue="origin", ax=ax)
        ax.set(
            title=f"{field.title()} vs MPG",
            xlabel=field.title(),
            ylabel="Miles per Gallon (MPG)",
        )
        fig.tight_layout()
        fig.savefig(OUT / f"{field}_vs_mpg.png", dpi=150)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(
        data=groups["year"],
        x="model_year",
        y="mpg",
        marker="o",
        ax=ax,
    )
    ax.set(
        title="Average MPG by Model Year",
        xlabel="Model year (dataset code)",
        ylabel="Average MPG",
    )
    fig.tight_layout()
    fig.savefig(OUT / "mpg_by_year.png", dpi=150)
    plt.close(fig)


def save_files(data, groups, missing_hp):
    """Write cleaned/grouped CSV files and short findings report."""
    OUT.mkdir(parents=True, exist_ok=True)

    for name, table in groups.items():
        table.to_csv(OUT / f"average_mpg_by_{name}.csv", index=False)

    data.to_csv(OUT / "cleaned_mpg_data.csv", index=False)

    best_origin = groups["origin"].iloc[0]
    best_cyl = groups["cylinders"].loc[
        groups["cylinders"]["mpg"].idxmax()
    ]
    years = groups["year"]

    report = [
        "CAR FUEL EFFICIENCY ANALYSIS — FINDINGS",
        "",
        "Objective: Explore how origin, cylinders, weight, horsepower and "
        "model year relate to fuel efficiency.",
        "Dataset: Seaborn built-in MPG dataset.",
        f"Rows analysed: {len(data)}",
        f"Missing horsepower values filled with median: {missing_hp}",
        "",
        f"Highest average MPG by origin: {best_origin['origin']} "
        f"({best_origin['mpg']:.2f}).",
        f"Highest average MPG cylinder group: "
        f"{int(best_cyl['cylinders'])} ({best_cyl['mpg']:.2f}).",
        f"Weight/MPG correlation: "
        f"{data['weight'].corr(data['mpg']):.2f}.",
        f"Horsepower/MPG correlation: "
        f"{data['horsepower'].corr(data['mpg']):.2f}.",
        f"Average MPG: {years.iloc[0]['mpg']:.2f} at year code "
        f"{int(years.iloc[0]['model_year'])}; "
        f"{years.iloc[-1]['mpg']:.2f} at code "
        f"{int(years.iloc[-1]['model_year'])}.",
        "",
        "Conclusion: Heavier and higher-horsepower cars tend to have "
        "lower MPG in this dataset. The 4-cylinder group has the highest "
        "average MPG in our comparison.",
        "Limitation: These historical patterns do not prove causation.",
    ]

    (OUT / "project_report.txt").write_text(
        "\n".join(report),
        encoding="utf-8",
    )


def main():
    try:
        data, missing_hp = clean_data(load_data())
        groups = summaries(data)
        make_charts(data, groups)
        save_files(data, groups, missing_hp)
        print(f"Done. Results saved to {OUT}")
    except (RuntimeError, OSError, KeyError, ValueError) as exc:
        print(f"Could not complete: {exc}")
        print("Install packages and check dataset availability.")


if __name__ == "__main__":
    main()
