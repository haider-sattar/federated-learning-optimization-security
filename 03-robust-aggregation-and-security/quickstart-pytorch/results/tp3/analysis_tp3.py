import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


RESULTS_DIR = Path("results/tp3")
FIG_DIR = RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


FILES = {
    "FedAvg none 0%": "fedavg_none_000.json",
    "FedAvg data 25%": "fedavg_data_025.json",
    "FedAvg data 50%": "fedavg_data_050.json",
    "FedAvg model 25%": "fedavg_model_025.json",
    "FedAvg model 50%": "fedavg_model_050.json",

    "FedMedian none 0%": "fedmedian_none_000.json",
    "FedMedian data 25%": "fedmedian_data_025.json",
    "FedMedian data 50%": "fedmedian_data_050.json",
    "FedMedian model 25%": "fedmedian_model_025.json",
    "FedMedian model 50%": "fedmedian_model_050.json",

    "Krum none 0%": "krum_none_000.json",
    "Krum data 25%": "krum_data_025.json",
    "Krum model 25%": "krum_model_025.json",
}


def load_results():
    frames = []

    for label, filename in FILES.items():
        path = RESULTS_DIR / filename

        if not path.exists():
            print(f"Missing: {path}")
            continue

        with path.open() as f:
            data = json.load(f)

        df = pd.DataFrame(data)
        df["experiment"] = label
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def plot_metric(df, metric):
    plt.figure(figsize=(12, 7))

    for experiment, group in df.groupby("experiment"):
        plt.plot(group["round"], group[metric], label=experiment)

    plt.xlabel("Round")
    plt.ylabel(metric)
    plt.title(f"TP3 comparison: {metric}")
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()

    output_path = FIG_DIR / f"{metric}.png"
    plt.savefig(output_path)
    plt.close()

    print(f"Saved {output_path}")


def print_summary(df):
    final = (
        df.sort_values("round")
        .groupby("experiment")
        .tail(1)
        [["experiment", "train_loss", "train_acc", "fed_eval_loss", "fed_eval_acc"]]
        .sort_values("fed_eval_acc", ascending=False)
    )

    print("\nFinal-round summary:")
    print(final.to_string(index=False))

    final.to_csv(RESULTS_DIR / "summary_table.csv", index=False)


def main():
    df = load_results()

    for metric in ["train_loss", "train_acc", "fed_eval_loss", "fed_eval_acc"]:
        plot_metric(df, metric)

    print_summary(df)


if __name__ == "__main__":
    main()
