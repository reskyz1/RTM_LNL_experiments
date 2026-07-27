import argparse
import glob
import os

import matplotlib.pyplot as plt
import pandas as pd


def load_data(csv_arg):
    if csv_arg:
        files = csv_arg
    else:
        files = sorted(glob.glob("results/filter_metrics*.csv"))

    if not files:
        raise FileNotFoundError("Nenhum CSV encontrado em results/filter_metrics*.csv")

    dfs = []
    for file in files:
        print(f"Lendo: {file}")
        df = pd.read_csv(file)
        df["source_file"] = os.path.basename(file)
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def plot_metric(df, metric, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    for noise_rate in sorted(df["noise_rate"].unique()):
        for filter_name in sorted(df["filter_name"].unique()):
            sub = df[
                (df["noise_rate"] == noise_rate)
                & (df["filter_name"] == filter_name)
            ].copy()

            if sub.empty:
                continue

            plt.figure(figsize=(9, 5))

            for loss in sorted(sub["loss"].unique()):
                loss_df = sub[sub["loss"] == loss].copy()

                # Se tiver mais de uma seed, tira média por época
                mean_df = (
                    loss_df.groupby("epoch", as_index=False)[metric]
                    .mean()
                    .sort_values("epoch")
                )

                plt.plot(
                    mean_df["epoch"],
                    mean_df[metric],
                    marker="o",
                    linewidth=1.8,
                    markersize=3,
                    label=loss,
                )

            plt.title(f"{metric} | {filter_name} | CIFAR-10 symmetric {int(noise_rate)}%")
            plt.xlabel("Epoch")
            plt.ylabel(metric)
            plt.ylim(0, 1.05)
            plt.grid(True, alpha=0.3)
            plt.legend()

            filename = f"{filter_name}_sym{int(noise_rate)}_{metric}.png"
            path = os.path.join(out_dir, filename)

            plt.tight_layout()
            plt.savefig(path, dpi=200)
            plt.close()

            print(f"Salvo: {path}")


def plot_grouped_prf(df, out_dir):
    """
    Gera um gráfico por loss + ruído + filtro,
    com Precision, Recall e F1 juntos.
    """
    os.makedirs(out_dir, exist_ok=True)

    for noise_rate in sorted(df["noise_rate"].unique()):
        for loss in sorted(df["loss"].unique()):
            for filter_name in sorted(df["filter_name"].unique()):
                sub = df[
                    (df["noise_rate"] == noise_rate)
                    & (df["loss"] == loss)
                    & (df["filter_name"] == filter_name)
                ].copy()

                if sub.empty:
                    continue

                plt.figure(figsize=(9, 5))

                for metric in ["clean_precision", "clean_recall", "clean_f1"]:
                    mean_df = (
                        sub.groupby("epoch", as_index=False)[metric]
                        .mean()
                        .sort_values("epoch")
                    )

                    label = metric.replace("clean_", "")
                    plt.plot(
                        mean_df["epoch"],
                        mean_df[metric],
                        marker="o",
                        linewidth=1.8,
                        markersize=3,
                        label=label,
                    )

                plt.title(f"{loss} | {filter_name} | CIFAR-10 symmetric {int(noise_rate)}%")
                plt.xlabel("Epoch")
                plt.ylabel("Metric value")
                plt.ylim(0, 1.05)
                plt.grid(True, alpha=0.3)
                plt.legend()

                filename = f"{loss}_{filter_name}_sym{int(noise_rate)}_precision_recall_f1.png"
                path = os.path.join(out_dir, filename)

                plt.tight_layout()
                plt.savefig(path, dpi=200)
                plt.close()

                print(f"Salvo: {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        nargs="*",
        default=None,
        help="Um ou mais CSVs. Se vazio, usa results/filter_metrics*.csv",
    )
    parser.add_argument("--out_dir", type=str, default="plots/filter_metrics")
    args = parser.parse_args()

    df = load_data(args.csv)

    # Garante tipos
    df["epoch"] = df["epoch"].astype(int)
    df["noise_rate"] = df["noise_rate"].astype(float)

    print("\nResumo encontrado:")
    print(df[["dataset", "loss", "noise_type", "noise_rate", "filter_name"]].drop_duplicates())

    metrics = [
        "clean_precision",
        "clean_recall",
        "clean_f1",
        "noise_precision",
        "noise_recall",
        "noise_f1",
    ]

    # Gráficos comparando os métodos para cada métrica
    for metric in metrics:
        if metric in df.columns:
            plot_metric(df, metric, args.out_dir)

    # Gráficos Precision/Recall/F1 juntos para cada método
    plot_grouped_prf(df, os.path.join(args.out_dir, "prf_juntos"))

    print("\nPronto. Gráficos salvos em:", args.out_dir)


if __name__ == "__main__":
    main()