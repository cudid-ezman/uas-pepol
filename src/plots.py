import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    auc,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from src.data import get_project_root


def save_figure(fig: plt.Figure, filename: str, config: dict):
    fig_dir = get_project_root() / config["paths"]["figures_dir"]
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_path = fig_dir / filename
    fig.savefig(out_path, dpi=config["plots"]["dpi"], bbox_inches="tight")
    return out_path


def plot_class_distribution(y: pd.Series, config: dict, save_name: str | None = None):
    order = config["data"]["class_order"]
    counts = y.value_counts().reindex(order, fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(counts.index, counts.values, color=["#2b9348", "#f4a261", "#d62828"])
    ax.set_title("Distribusi Kelas Kualitas Air")
    ax.set_xlabel("Kelas")
    ax.set_ylabel("Jumlah Sampel")
    total = counts.sum()
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / total if total else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + total * 0.015,
            f"{val} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    if save_name:
        save_figure(fig, save_name, config)
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame, cols: list[str], config: dict, save_name: str | None = None
):
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(7, 5.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        ax=ax,
    )
    ax.set_title("Matriks Korelasi Fitur")
    fig.tight_layout()
    if save_name:
        save_figure(fig, save_name, config)
    return fig


def plot_confusion_matrix(
    y_true,
    y_pred,
    config: dict,
    title: str = "Confusion Matrix",
    save_name: str | None = None,
):
    order = config["data"]["class_order"]
    cm = confusion_matrix(y_true, y_pred, labels=order)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=order,
        yticklabels=order,
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    fig.tight_layout()
    if save_name:
        save_figure(fig, save_name, config)
    return fig


def plot_roc_curves(
    y_true,
    y_proba: np.ndarray,
    model_classes,
    config: dict,
    title: str = "Kurva ROC (One-vs-Rest)",
    save_name: str | None = None,
):
    order = config["data"]["class_order"]
    idx = [list(model_classes).index(c) for c in order]
    proba = y_proba[:, idx]
    y_bin = label_binarize(y_true, classes=order)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for i, cls in enumerate(order):
        fpr, tpr, _ = roc_curve(y_bin[:, i], proba[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{cls} (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Acak")
    ax.set_title(title)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    if save_name:
        save_figure(fig, save_name, config)
    return fig


def plot_pr_curves(
    y_true,
    y_proba: np.ndarray,
    model_classes,
    config: dict,
    title: str = "Kurva Precision-Recall (One-vs-Rest)",
    save_name: str | None = None,
):
    order = config["data"]["class_order"]
    idx = [list(model_classes).index(c) for c in order]
    proba = y_proba[:, idx]
    y_bin = label_binarize(y_true, classes=order)

    fig, ax = plt.subplots(figsize=(6.5, 5))
    for i, cls in enumerate(order):
        prec, rec, _ = precision_recall_curve(y_bin[:, i], proba[:, i])
        ap = average_precision_score(y_bin[:, i], proba[:, i])
        ax.plot(rec, prec, lw=2, label=f"{cls} (AP = {ap:.3f})")
    ax.set_title(title)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="lower left")
    fig.tight_layout()
    if save_name:
        save_figure(fig, save_name, config)
    return fig


def plot_tradeoff(
    df_summary: pd.DataFrame,
    config: dict,
    title: str = "Trade-off Macro-F1 vs Waktu Inferensi",
    save_name: str | None = None,
):
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x = df_summary["predict_time_s_mean"].values * 1000.0
    y = df_summary["f1_macro_mean"].values
    yerr = df_summary["f1_macro_std"].fillna(0).values
    ax.errorbar(x, y, yerr=yerr, fmt="o", capsize=4, markersize=8, color="#1d3557")
    for xi, yi, label in zip(x, y, df_summary["model"].values):
        ax.annotate(label, (xi, yi), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_title(title)
    ax.set_xlabel("Waktu Inferensi Rata-rata per Fold (ms)")
    ax.set_ylabel("Macro-F1 (CV)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    if save_name:
        save_figure(fig, save_name, config)
    return fig
