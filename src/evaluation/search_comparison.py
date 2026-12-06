"""Figuras da comparação Algoritmo Genético vs. GridSearchCV (qualidade, custo e convergência)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

# Cores distinguíveis também em escala de cinza e por daltônicos (azul / laranja / cinza).
CORES = {"grid": "#1f77b4", "genetic": "#e07b00", "random": "#7f7f7f"}
CURTO = {"grid": "GridSearchCV", "genetic": "Algoritmo\nGenético", "random": "Busca aleatória\n(mesmo orçamento)"}


def _ordem(result: Mapping[str, Any]) -> list[str]:
    return [m for m in ("grid", "genetic", "random") if m in result["methods"]]


def _salvar(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_quality_figure(result: Mapping[str, Any], path: str | Path) -> Path:
    """F1 macro na validação cruzada (com desvio) e no teste oficial, por método."""
    nomes = _ordem(result)
    cv = [result["methods"][n]["cv_f1_macro"]["mean"] for n in nomes]
    sd = [result["methods"][n]["cv_f1_macro"]["std"] for n in nomes]
    te = [result["methods"][n]["test_metrics"]["f1_macro"] for n in nomes]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.arange(len(nomes))
    w = 0.36
    b1 = ax.bar(x - w / 2, cv, w, yerr=sd, capsize=4, color=[CORES[n] for n in nomes],
                label="F1 macro — validação cruzada (média ± desvio)")
    b2 = ax.bar(x + w / 2, te, w, color=[CORES[n] for n in nomes], alpha=0.55, hatch="//",
                edgecolor="white", label="F1 macro — teste oficial")
    baixo = max(min(c - s for c, s in zip(cv, sd)) - 0.02, 0)
    ax.set_ylim(baixo, max(max(cv) + max(sd), max(te)) + 0.012)
    for barras in (b1, b2):  # valores na base das barras, longe das barras de erro
        for b in barras:
            ax.text(b.get_x() + b.get_width() / 2, baixo + 0.002, f"{b.get_height():.4f}",
                    ha="center", va="bottom", fontsize=8, rotation=90,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5, "alpha": 0.85})
    ax.set_xticks(x, [CURTO[n] for n in nomes])
    ax.set_ylabel("F1 macro")
    ax.set_title("Qualidade da busca (eixo y truncado)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    return _salvar(fig, Path(path))


def save_cost_figure(result: Mapping[str, Any], path: str | Path) -> Path:
    """Número de avaliações de modelo e tempo total de busca, por método."""
    nomes = _ordem(result)
    aval = [result["methods"][n]["n_model_evaluations"] for n in nomes]
    segundos = [result["methods"][n]["timing_seconds"]["search"] for n in nomes]
    em_min = max(segundos) >= 120  # abaixo de 2 min, segundos são mais legíveis
    tempo = [s / 60 for s in segundos] if em_min else segundos

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, valores, titulo, fmt in (
        (axes[0], aval, "Avaliações de modelo\n(candidato × 5 folds)", "{:.0f}"),
        (axes[1], tempo, f"Tempo de busca ({'minutos' if em_min else 'segundos'})", "{:.1f}"),
    ):
        barras = ax.bar(range(len(nomes)), valores, color=[CORES[n] for n in nomes])
        for b, v in zip(barras, valores):
            ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(nomes)), [CURTO[n] for n in nomes], fontsize=8)
        ax.set_title(titulo, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    return _salvar(fig, Path(path))


def save_convergence_figure(result: Mapping[str, Any], path: str | Path) -> Path:
    """Melhor e média do F1 macro (CV) por geração do AG, contra o melhor valor do grid."""
    hist = result["methods"]["genetic"]["history"]
    ger = [h["generation"] for h in hist]
    melhor = [h["best_cv_f1_macro"] for h in hist]
    media = [h["mean_cv_f1_macro"] for h in hist]
    acum = [h["cumulative_evaluations"] for h in hist]
    grid_best = result["methods"]["grid"]["cv_f1_macro"]["mean"]
    grid_n = result["methods"]["grid"]["n_model_evaluations"]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(ger, melhor, "-o", color=CORES["genetic"], label="AG — melhor da geração")
    ax.plot(ger, media, "--s", color=CORES["genetic"], alpha=0.6, label="AG — média da população")
    ax.axhline(grid_best, color=CORES["grid"], ls=":", lw=2,
               label=f"melhor do GridSearchCV ({grid_n} avaliações)")
    ax.set_xlabel("Geração")
    ax.set_ylabel("F1 macro (validação cruzada)")
    ax.set_xticks(ger)
    sec = ax.secondary_xaxis("top")
    sec.set_xticks(ger, [str(a) for a in acum], fontsize=7)
    sec.set_xlabel("avaliações de modelo acumuladas (sem repetições)", fontsize=8)
    ax.set_title("Convergência do Algoritmo Genético", pad=34)
    ax.legend(loc="lower right", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return _salvar(fig, Path(path))


def save_search_figures(result: Mapping[str, Any], output_dir: str | Path) -> dict[str, Path]:
    """Grava as três figuras em ``<output_dir>/figures/``."""
    pasta = Path(output_dir) / "figures"
    return {
        "quality": save_quality_figure(result, pasta / "ga_vs_gridsearch_f1.png"),
        "cost": save_cost_figure(result, pasta / "ga_vs_gridsearch_cost.png"),
        "convergence": save_convergence_figure(result, pasta / "ga_convergence_tfidf.png"),
    }
