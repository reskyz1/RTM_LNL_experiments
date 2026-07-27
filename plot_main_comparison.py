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


def build_comparison_df(df, noise_rate, gmm_from_loss="rtcatoni"):
    """
    Cria uma tabela com 4 métodos:
    - GMM + Small loss: usa filter_name == gmm_small_loss
      vindo de um modelo de referência, por padrão rtcatoni.
    - RT-Catoni, RT-Log-sum, RT-Welsch+: usam filter_name == small_loss_sigma.
    """

    rows = []

    # 1. GMM + Small loss
    gmm_df = df[
        (df["noise_rate"] == noise_rate)
        & (df["filter_name"] == "gmm_small_loss")
        & (df["loss"] == gmm_from_loss)
    ].copy()

    if not gmm_df.empty:
        gmm_df["method"] = "GMM + Small loss"
        rows.append(gmm_df)

    # 2. M-estimators do artigo usando small_loss_sigma
    for loss, label in LOSS_LABELS.items():
        method_df = df[
            (df["noise_rate"] == noise_rate)
            & (df["filter_name"] == "small_loss_sigma")
            & (df["loss"] == loss)
        ].copy()

        if not method_df.empty:
            method_df["method"] = label
            rows.append(method_df)

    if not rows:
        return pd.DataFrame()

    return pd.concat(rows, ignore_index=True)


def plot_metric(comp_df, metric, noise_rate, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    plt.figure(figsize=(9, 5))

    for method in ["GMM + Small loss", "RT-Catoni", "RT-Log-sum", "RT-Welsch+"]:
        sub = comp_df[comp_df["method"] == method].copy()

        if sub.empty:
            continue

        # Se houver mais de uma seed, calcula média por época.
        mean_df = (
            sub.groupby("epoch", as_index=False)[metric]
            .mean()
            .sort_values("epoch")
        )

        plt.plot(
            mean_df["epoch"],
            mean_df[metric],
            marker="o",
            markersize=3,
            linewidth=1.8,
            label=method,
        )

    plt.title(f"{METRIC_LABELS[metric]} da filtragem | CIFAR-10 symmetric {int(noise_rate)}%")
    plt.xlabel("Epoch")
    plt.ylabel(METRIC_LABELS[metric])
    plt.ylim(0, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()

    filename = f"comparison_sym{int(noise_rate)}_{metric}.png"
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
        help="CSVs de métricas. Se vazio, usa results/filter_metrics*.csv",
    )
    parser.add_argument("--out_dir", type=str, default="plots/main_comparison")
    parser.add_argument(
        "--gmm_from_loss",
        type=str,
        default="rtcatoni",
        choices=["rtcatoni", "rtlogsum", "rtwelschp"],
        help="De qual treino pegar a curva GMM + small loss.",
    )
    args = parser.parse_args()

    files = args.csv
    if not files:
        files = sorted(glob.glob("results/filter_metrics*.csv"))

    df = load_csvs(files)

    print("\nCombinações encontradas:")
    print(
        df[["loss", "noise_type", "noise_rate", "filter_name"]]
        .drop_duplicates()
        .sort_values(["noise_rate", "loss", "filter_name"])
    )

    for noise_rate in sorted(df["noise_rate"].unique()):
        comp_df = build_comparison_df(
            df,
            noise_rate=noise_rate,
            gmm_from_loss=args.gmm_from_loss,
        )

        if comp_df.empty:
            print(f"Nada para plotar em noise_rate={noise_rate}")
            continue

        for metric in ["clean_precision", "clean_recall", "clean_f1"]:
            plot_metric(comp_df, metric, noise_rate, args.out_dir)

    print("\nPronto. Gráficos principais salvos em:", args.out_dir)


if __name__ == "__main__":
    main()