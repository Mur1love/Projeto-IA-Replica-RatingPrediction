"""Figuras de avaliação (Issue 7 e matriz de confusão 5x5 com mapa de calor)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

_LABELS = [0, 1, 2, 3, 4]


def recall_normalized(cm: np.ndarray) -> np.ndarray:
    """Percentual por linha (cada linha = classe real soma 100%; diagonal = recall).

    Linhas sem nenhum exemplo ficam com 0 em vez de NaN.
    """
    cm = np.asarray(cm, dtype=float)
    totais = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, totais, out=np.zeros_like(cm), where=totais > 0) * 100.0


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    path: str | Path,
    *,
    display_labels: tuple = (1, 2, 3, 4, 5),
    title: str = "Matriz de confusão — Regressão Logística (TF-IDF)",
) -> Path:
    """Salva a matriz de confusão (labels 0..4, exibidos 1..5) em PNG.

    ``title`` tem como padrão o título do baseline; outros modelos informam o seu.
    """
    cm = confusion_matrix(y_true, y_pred, labels=_LABELS)
    _, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=list(display_labels)).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(title)
    ax.set_xlabel("Predito (rating)")
    ax.set_ylabel("Verdadeiro (rating)")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def save_confusion_heatmap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    path: str | Path,
    *,
    display_labels: tuple = (1, 2, 3, 4, 5),
    title: str = "Matriz de confusão 5x5",
) -> Path:
    """Mapa de calor 5x5 lado a lado: contagens brutas e % normalizada por recall.

    O painel da direita divide cada linha pelo total da classe real, então a
    diagonal é o recall de cada estrela e cada linha soma 100%.
    """
    cm = confusion_matrix(y_true, y_pred, labels=_LABELS)
    pct = recall_normalized(cm)
    labels = list(display_labels)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    paineis = (
        (axes[0], cm, "Valores brutos", lambda v: f"{int(v)}", cm.max()),
        (axes[1], pct, "% por classe real (recall)", lambda v: f"{v:.1f}%", 100.0),
    )
    for ax, dados, subtitulo, fmt, vmax in paineis:
        im = ax.imshow(dados, cmap="Blues", vmin=0, vmax=max(vmax, 1))
        ax.set_xticks(range(5), labels)
        ax.set_yticks(range(5), labels)
        ax.set_xlabel("Predito (rating)")
        ax.set_ylabel("Verdadeiro (rating)")
        ax.set_title(subtitulo)
        for i in range(5):
            for j in range(5):
                escuro = dados[i, j] > 0.5 * max(vmax, 1)
                ax.text(j, i, fmt(dados[i, j]), ha="center", va="center",
                        color="white" if escuro else "black", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path
