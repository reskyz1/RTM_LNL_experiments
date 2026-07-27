import csv
import os

import numpy as np
import torch
import torch.nn as nn

from option import args
from loss import PManager


_ce_none = nn.CrossEntropyLoss(reduction="none")


def _safe_div(num, den):
    return float(num) / float(den) if den != 0 else 0.0


def _binary_metrics(pred_positive, true_positive):
    """
    pred_positive: array booleano
    true_positive: array booleano
    """
    pred_positive = np.asarray(pred_positive).astype(bool)
    true_positive = np.asarray(true_positive).astype(bool)

    tp = np.logical_and(pred_positive, true_positive).sum()
    fp = np.logical_and(pred_positive, np.logical_not(true_positive)).sum()
    fn = np.logical_and(np.logical_not(pred_positive), true_positive).sum()
    tn = np.logical_and(np.logical_not(pred_positive), np.logical_not(true_positive)).sum()

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def _threshold_with_offset(losses_cpu, cop):
    """
    Reproduz a lógica de threshold_offset usada nas losses truncadas.
    losses_cpu: tensor CPU com loss por amostra.
    cop: float.
    """
    threshold = float(cop)

    if getattr(args, "threshold_offset", 0) != 0:
        losses_np = losses_cpu.detach().cpu().numpy()
        memorize_rate = float((losses_np <= threshold).mean())
        memorize_rate += args.threshold_offset / 100.0
        percentile = min(max(memorize_rate * 100.0, 0.0), 100.0)
        threshold = float(np.percentile(losses_np, percentile))

    return threshold


def collect_train_losses(net, train_loader):
    """
    Calcula CE loss por amostra no conjunto de treino.
    Usa os labels ruidosos, porque é assim que o treino vê os dados.

    Retorna:
      losses_cpu: tensor [N]
      indices_cpu: tensor [N] com índices originais do dataset
      labels_cpu: tensor [N] com labels observados/ruidosos usados no treino
    """
    net.eval()

    all_losses = []
    all_indices = []
    all_labels = []

    with torch.no_grad():
        for x, y, idx in train_loader:
            x = x.to(args.device)
            y = y.to(args.device)

            logits = net(x)
            losses = _ce_none(logits, y)

            all_losses.append(losses.detach().cpu())
            all_indices.append(idx.detach().cpu().long())
            all_labels.append(y.detach().cpu().long())

    losses_cpu = torch.cat(all_losses, dim=0)
    indices_cpu = torch.cat(all_indices, dim=0)
    labels_cpu = torch.cat(all_labels, dim=0)

    return losses_cpu, indices_cpu, labels_cpu


def _make_row(
    filter_name,
    pred_clean,
    true_noise,
    threshold,
    epoch,
    seed,
    train_acc,
    val_acc,
    test_acc,
    extra=None,
):
    """
    pred_clean: True se o método selecionou a amostra como limpa.
    true_noise: True se a amostra é realmente ruidosa.
    """
    pred_clean = np.asarray(pred_clean).astype(bool)
    true_noise = np.asarray(true_noise).astype(bool)
    true_clean = np.logical_not(true_noise)

    clean_metrics = _binary_metrics(pred_clean, true_clean)

    pred_noise = np.logical_not(pred_clean)
    noise_metrics = _binary_metrics(pred_noise, true_noise)

    row = {
        "dataset": args.dataset,
        "loss": args.loss,
        "noise_type": args.noise_type,
        "noise_rate": args.noise_rate,
        "seed": seed,
        "epoch": epoch,
        "filter_name": filter_name,
        "threshold": threshold,
        "selected_clean_rate": float(pred_clean.mean()),
        "true_noise_rate_in_train_subset": float(true_noise.mean()),

        "clean_precision": clean_metrics["precision"],
        "clean_recall": clean_metrics["recall"],
        "clean_f1": clean_metrics["f1"],
        "clean_tp": clean_metrics["tp"],
        "clean_fp": clean_metrics["fp"],
        "clean_fn": clean_metrics["fn"],
        "clean_tn": clean_metrics["tn"],

        "noise_precision": noise_metrics["precision"],
        "noise_recall": noise_metrics["recall"],
        "noise_f1": noise_metrics["f1"],
        "noise_tp": noise_metrics["tp"],
        "noise_fp": noise_metrics["fp"],
        "noise_fn": noise_metrics["fn"],
        "noise_tn": noise_metrics["tn"],

        "train_acc": train_acc,
        "val_acc": val_acc,
        "test_acc": test_acc,
    }

    if extra:
        row.update(extra)

    return row

def classwise_sigma_filter(losses_cpu, labels_cpu):
    """
    Calcula um threshold sigma separado para cada classe observada.

    Para cada classe c:
      mediana_c = median(losses_c)
      tau_c = losses_c[losses_c <= mediana_c]
      media_c = mean(tau_c)
      desvpad_c = std(tau_c)
      sigma_c = media_c + 3 * desvpad_c

    A amostra i da classe c é considerada limpa se:
      loss_i <= sigma_c

    Retorna:
      pred_clean: array booleano [N]
      thresholds_by_class: dict com estatísticas por classe
    """
    losses_np = losses_cpu.detach().cpu().numpy()
    labels_np = labels_cpu.detach().cpu().numpy()

    pred_clean = np.zeros_like(losses_np, dtype=bool)
    thresholds_by_class = {}

    classes = sorted(np.unique(labels_np).tolist())

    for c in classes:
        mask = labels_np == c
        class_losses = losses_np[mask]

        if len(class_losses) == 0:
            continue

        median = np.median(class_losses)
        tau = class_losses[class_losses <= median]

        if len(tau) <= 1:
            mean = float(np.mean(class_losses))
            std = float(np.std(class_losses))
        else:
            mean = float(np.mean(tau))
            std = float(np.std(tau))

        sigma = mean + 3.0 * std

        pred_clean[mask] = class_losses <= sigma

        thresholds_by_class[int(c)] = {
            "mean": mean,
            "std": std,
            "sigma": float(sigma),
            "n_class": int(mask.sum()),
            "selected_rate_class": float(pred_clean[mask].mean()),
        }

    return pred_clean, thresholds_by_class

def evaluate_filter_metrics(
    net,
    train_loader,
    is_noise,
    epoch,
    seed,
    train_acc,
    val_acc,
    test_acc,
):
    """
    Calcula métricas de filtragem:
    1. small_loss_sigma: loss <= sigma
    2. gmm_small_loss: componente de menor loss do GMM
    """
    losses_cpu, indices_cpu, labels_cpu = collect_train_losses(net, train_loader)

    is_noise_cpu = is_noise.detach().cpu()
    true_noise = is_noise_cpu[indices_cpu].numpy().astype(bool)

    rows = []

    # 1. Small loss com threshold sigma do RTM
    cop = PManager.cop_estimate(losses_cpu).detach().cpu().item()
    threshold = _threshold_with_offset(losses_cpu, cop)

    pred_clean_sigma = losses_cpu.numpy() <= threshold

    rows.append(
        _make_row(
            filter_name="small_loss_sigma",
            pred_clean=pred_clean_sigma,
            true_noise=true_noise,
            threshold=threshold,
            epoch=epoch,
            seed=seed,
            train_acc=train_acc,
            val_acc=val_acc,
            test_acc=test_acc,
            extra={
                "loss_mean": float(losses_cpu.mean().item()),
                "loss_std": float(losses_cpu.std().item()),
            },
        )
    )

        # 1b. Small loss com threshold sigma calculado por classe
    pred_clean_classwise, thresholds_by_class = classwise_sigma_filter(
        losses_cpu=losses_cpu,
        labels_cpu=labels_cpu,
    )

    class_sigmas = [v["sigma"] for v in thresholds_by_class.values()]
    class_means = [v["mean"] for v in thresholds_by_class.values()]
    class_stds = [v["std"] for v in thresholds_by_class.values()]
    class_selected_rates = [v["selected_rate_class"] for v in thresholds_by_class.values()]

    rows.append(
        _make_row(
            filter_name="classwise_sigma",
            pred_clean=pred_clean_classwise,
            true_noise=true_noise,
            threshold=float(np.mean(class_sigmas)) if class_sigmas else 0.0,
            epoch=epoch,
            seed=seed,
            train_acc=train_acc,
            val_acc=val_acc,
            test_acc=test_acc,
            extra={
                "loss_mean": float(losses_cpu.mean().item()),
                "loss_std": float(losses_cpu.std().item()),

                "class_mean_mean": float(np.mean(class_means)) if class_means else 0.0,
                "class_mean_std": float(np.std(class_means)) if class_means else 0.0,

                "class_std_mean": float(np.mean(class_stds)) if class_stds else 0.0,
                "class_std_std": float(np.std(class_stds)) if class_stds else 0.0,

                "class_sigma_mean": float(np.mean(class_sigmas)) if class_sigmas else 0.0,
                "class_sigma_std": float(np.std(class_sigmas)) if class_sigmas else 0.0,

                "class_selected_rate_mean": float(np.mean(class_selected_rates)) if class_selected_rates else 0.0,
                "class_selected_rate_std": float(np.std(class_selected_rates)) if class_selected_rates else 0.0,
            },
        )
    )

    # 2. GMM + small loss, estilo DivideMix
    if getattr(args, "gmm_metrics", True):
        try:
            from sklearn.mixture import GaussianMixture

            losses_np = losses_cpu.numpy()
            min_loss = losses_np.min()
            max_loss = losses_np.max()
            norm_losses = (losses_np - min_loss) / (max_loss - min_loss + 1e-12)
            norm_losses_2d = norm_losses.reshape(-1, 1)

            gmm = GaussianMixture(
                n_components=2,
                max_iter=20,
                tol=1e-2,
                reg_covar=5e-4,
                random_state=seed,
            )
            gmm.fit(norm_losses_2d)

            probs = gmm.predict_proba(norm_losses_2d)
            means = gmm.means_.reshape(-1)

            clean_component = int(np.argmin(means))
            clean_prob = probs[:, clean_component]

            pred_clean_gmm = clean_prob > 0.5

            rows.append(
                _make_row(
                    filter_name="gmm_small_loss",
                    pred_clean=pred_clean_gmm,
                    true_noise=true_noise,
                    threshold=0.5,
                    epoch=epoch,
                    seed=seed,
                    train_acc=train_acc,
                    val_acc=val_acc,
                    test_acc=test_acc,
                    extra={
                        "gmm_clean_component": clean_component,
                        "gmm_mean_component_0": float(means[0]),
                        "gmm_mean_component_1": float(means[1]),
                        "gmm_avg_clean_prob": float(clean_prob.mean()),
                        "loss_mean": float(losses_cpu.mean().item()),
                        "loss_std": float(losses_cpu.std().item()),
                    },
                )
            )

        except Exception as e:
            print(f"[metrics] GMM não calculado nesta época: {repr(e)}", flush=True)

    return rows


def append_metrics_csv(path, rows):
    if not rows:
        return

    os.makedirs(os.path.dirname(path), exist_ok=True)

    # Pega a união de todas as chaves, porque small_loss_sigma e gmm_small_loss
    # não têm exatamente as mesmas colunas.
    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)

    file_exists = os.path.exists(path)

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        if not file_exists:
            writer.writeheader()

        for row in rows:
            writer.writerow(row)