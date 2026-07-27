import argparse
import glob
import os

import matplotlib.pyplot as plt
import pandas as pd


LOSS_LABELS = {
    "rtcatoni": "RT-Catoni",
    "rtlogsum": "RT-Log-sum",
    "rtwelschp": "RT-Welsch+",
}

METRIC_LABELS = {
    "clean_precision": "Precision",
    "clean_recall": "Recall",
    "clean_f1": "F1",
}


def load_csvs(files):
    if not files:
        files = sorted(glob.glob("results/filter_metrics*.csv"))

    dfs = []
    for file in files:
        print(f"Lendo: {file}")
        df = pd.read_csv(file)
        df["source_file"] = os.path.basename(file)
        dfs.append(df)

    if not dfs:
        raise FileNotFoundError("Nenhum CSV encontrado.")

    df = pd.concat(dfs, ignore_index=True)
    df["epoch"] = df["epoch"].astype(int)
    df["noise_rate"] = df["noise_rate"].astype(float)

    return df


def make_method_name(row):
    base = LOSS_LABELS.get(row["loss"], row["loss"])

    if row["filter_name"] == "small_loss_sigma":
        return f"{base} global"
    if row["filter_name"] == "classwise_sigma":
        return f"{base} classwise"
    if row["filter_name"] == "gmm_small_loss":
        return "GMM + Small loss"

    return row["filter_name"]


def plot_metric(df, metric, noise_type, noise_rate, out_dir, include_gmm=False):
    os.makedirs(out_dir, exist_ok=True)

    sub = df[
        (df["noise_type"] == noise_type)
        & (df["noise_rate"] == noise_rate)
        & (df["filter_name"].isin(["small_loss_sigma", "classwise_sigma", "gmm_small_loss"]))
    ].copy()

    if not include_gmm:
        sub = sub[sub["filter_name"] != "gmm_small_loss"]

    if sub.empty:
        print(f"Nada para plotar: {noise_type} {noise_rate} {metric}")
        return

    sub["method"] = sub.apply(make_method_name, axis=1)

    plt.figure(figsize=(11, 6))

    method_order = []
    for loss in ["rtcatoni", "rtlogsum", "rtwelschp"]:
        label = LOSS_LABELS[loss]
        method_order.append(f"{label} global")
        method_order.append(f"{label} classwise")

    if include_gmm:
        method_order = ["GMM + Small loss"] + method_order

    for method in method_order:
        method_df = sub[sub["method"] == method]

        if method_df.empty:
            continue

        mean_df = (
            method_df.groupby("epoch", as_index=False)[metric]
            .mean()
            .sort_values("epoch")
        )

        plt.plot(
            mean_df["epoch"],
            mean_df[metric],
            marker="o",
            markersize=3,
            linewidth=1.7,
            label=method,
        )

    plt.title(f"{METRIC_LABELS[metric]} | {noise_type} {int(noise_rate)}% | global vs classwise")
    plt.xlabel("Epoch")
    plt.ylabel(METRIC_LABELS[metric])
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)

    safe_noise_type = noise_type.replace("/", "_")
    filename = f"classwise_{safe_noise_type}{int(noise_rate)}_{metric}.png"
    path = os.path.join(out_dir, filename)

    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()

    print(f"Salvo: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", nargs="*", default=None)
    parser.add_argument("--out_dir", type=str, default="plots/classwise_comparison")
    parser.add_argument("--include_gmm", action="store_true")
    args = parser.parse_args()

    df = load_csvs(args.csv)

    print("\nCombinações encontradas:")
    print(
        df[["loss", "noise_type", "noise_rate", "filter_name"]]
        .drop_duplicates()
        .sort_values(["noise_type", "noise_rate", "loss", "filter_name"])
    )

    for noise_type in sorted(df["noise_type"].unique()):
        for noise_rate in sorted(df["noise_rate"].unique()):
            subset = df[(df["noise_type"] == noise_type) & (df["noise_rate"] == noise_rate)]
            if subset.empty:
                continue

            for metric in ["clean_precision", "clean_recall", "clean_f1"]:
                plot_metric(
                    df=df,
                    metric=metric,
                    noise_type=noise_type,
                    noise_rate=noise_rate,
                    out_dir=args.out_dir,
                    include_gmm=args.include_gmm,
                )

    print("\nPronto. Gráficos salvos em:", args.out_dir)


if __name__ == "__main__":
    main()