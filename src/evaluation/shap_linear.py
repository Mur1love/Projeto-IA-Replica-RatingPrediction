"""SHAP (``LinearExplainer``) para modelos lineares sobre TF-IDF (Issue 35).

Para um modelo linear ``f(x) = coef @ x + intercept`` o SHAP é exato e barato:
``shap_j = coef_j * (x_j - média_do_fundo_j)``. Por isso basta uma amostra pequena
de *background* do treino (limite de RAM no Colab); o resultado é aditivo:
``soma(SHAP) + valor_esperado == decision_function``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # execução sem display (Colab/terminal)

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

CHUNK = 250  # linhas por bloco: evita materializar (n x termos x classes) em float64


def stratified_sample_idx(y: np.ndarray, n: int, seed: int = 42) -> np.ndarray:
    """Índices ordenados de ``n`` linhas estratificadas por rótulo (todas, se ``n >= len(y)``)."""
    if n >= len(y):
        return np.arange(len(y))
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    return np.sort(idx)


def linear_shap_values(model, x_background, x_explain, chunk: int = CHUNK) -> tuple[np.ndarray, np.ndarray]:
    """SHAP por classe de um modelo linear já ajustado.

    Devolve ``(valores, esperado)``: ``valores`` com forma ``(classes, amostras, termos)``
    em ``float32`` e ``esperado`` com forma ``(classes,)``. ``x_background`` pode ser
    esparso; o cálculo é feito em blocos de ``chunk`` linhas de ``x_explain``.
    """
    import shap

    # max_samples explícito: por padrão o shap sorteia só 100 linhas do background em silêncio.
    masker = shap.maskers.Independent(x_background, max_samples=x_background.shape[0])
    explainer = shap.LinearExplainer(model, masker)
    esperado = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    blocos = []
    for ini in range(0, x_explain.shape[0], chunk):
        v = np.asarray(explainer.shap_values(x_explain[ini:ini + chunk]))
        if v.ndim == 2:  # modelo binário: (n, termos)
            v = v[:, :, None]
        blocos.append(v.transpose(2, 0, 1).astype(np.float32))  # (classes, n, termos)
    return np.concatenate(blocos, axis=1), esperado


def top_terms(valores: np.ndarray, nomes: Sequence[str], k: int = 20) -> list[tuple[str, float]]:
    """Os ``k`` termos de maior |SHAP| médio (média sobre classes e amostras)."""
    peso = np.abs(valores).mean(axis=(0, 1)) if valores.ndim == 3 else np.abs(valores).mean(axis=0)
    ordem = np.argsort(peso)[::-1][:k]
    return [(str(nomes[i]), float(peso[i])) for i in ordem]


def _barra(peso: np.ndarray, nomes: Sequence[str], titulo: str, caminho: Path, k: int) -> None:
    ordem = np.argsort(peso)[::-1][:k]
    plt.figure(figsize=(8, 6))
    plt.barh(np.arange(len(ordem))[::-1], peso[ordem])
    plt.yticks(np.arange(len(ordem))[::-1], [nomes[i] for i in ordem])
    plt.xlabel("|SHAP| médio")
    plt.title(titulo)
    plt.tight_layout()
    plt.savefig(caminho, dpi=150)
    plt.close()


def save_shap_bars(
    valores: np.ndarray,
    nomes: Sequence[str],
    out_dir: str | Path,
    prefix: str,
    model_label: str,
    k: int = 20,
) -> list[Path]:
    """Grava ``<prefix>_global_bar.png`` e ``<prefix>_classe_{1..C}.png`` (|SHAP| médio)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = valores.shape[1]
    caminhos = []
    destino = out / f"{prefix}_global_bar.png"
    _barra(np.abs(valores).mean(axis=(0, 1)), nomes,
           f"SHAP global — {model_label} (amostra de {n} avaliações)", destino, k)
    caminhos.append(destino)
    for c in range(valores.shape[0]):
        destino = out / f"{prefix}_classe_{c + 1}.png"
        _barra(np.abs(valores[c]).mean(axis=0), nomes,
               f"SHAP classe {c + 1} estrelas — {model_label}", destino, k)
        caminhos.append(destino)
    return caminhos
