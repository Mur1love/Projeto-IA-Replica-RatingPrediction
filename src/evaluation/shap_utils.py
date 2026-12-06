"""Utilitários de SHAP para modelos de árvore com TF-IDF (Issue de SHAP no RF e no GBT).

Só numpy e matplotlib: o pacote ``shap`` fica no notebook, para que estas funções sejam
testáveis sem ele.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def normalize_shap_values(valores, n_classes: int = 5) -> np.ndarray:
    """Devolve os valores SHAP como array (classes, amostras, features).

    Aceita os dois formatos do ``shap``: lista com uma matriz (n, features) por classe
    (versões antigas) ou array 3D (n, features, classes) (versões novas).
    """
    if isinstance(valores, (list, tuple)):
        arr = np.stack([np.asarray(v) for v in valores], axis=0)
    else:
        arr = np.asarray(valores)
        if arr.ndim != 3:
            raise ValueError(f"esperava valores SHAP 3D ou lista por classe; recebi shape {arr.shape}")
        if arr.shape[-1] == n_classes:
            arr = arr.transpose(2, 0, 1)
        elif arr.shape[0] != n_classes:
            raise ValueError(f"nenhum eixo tem {n_classes} classes: shape {arr.shape}")
    if arr.ndim != 3 or arr.shape[0] != n_classes:
        raise ValueError(f"esperava {n_classes} classes; shape final {arr.shape}")
    return arr


def shap_gradient_boosting(modelo, X, tree_explainer_cls, progresso=None):
    """SHAP exato de um ``GradientBoostingClassifier`` multiclasse, árvore por árvore.

    O ``shap`` (0.54) só aceita o GBT binário. Mas o escore bruto da classe k é
    ``init_k + taxa * soma_i arvore_(i,k)(x)`` e o SHAP de caminho (TreeSHAP) é aditivo entre
    árvores; então o SHAP da classe k é a soma dos SHAP de cada ``DecisionTreeRegressor``
    (que o ``shap`` aceita), vezes a taxa de aprendizado. O valor esperado soma o escore
    inicial (``init_``) e os valores esperados das árvores.

    ``X``: matriz densa (amostras, features); ``tree_explainer_cls``: ``shap.TreeExplainer``
    (passado como argumento para este módulo não depender do ``shap``).
    Devolve ``(por_classe, esperado)`` com shapes (classes, amostras, features) e (classes,),
    no espaço dos escores brutos (log-odds, o mesmo de ``decision_function``).
    """
    import time

    estimadores = np.asarray(modelo.estimators_)  # (n_estimators, n_classes)
    n_est, n_cls = estimadores.shape
    taxa = float(modelo.learning_rate)
    X = np.asarray(X)
    n, f = X.shape
    por_classe = np.zeros((n_cls, n, f))
    esperado = np.zeros(n_cls)
    soma_arvores = np.zeros((n, n_cls))
    t0 = time.perf_counter()
    for k in range(n_cls):
        for i in range(n_est):
            arvore = estimadores[i, k]
            ex = tree_explainer_cls(arvore)
            v = np.asarray(ex.shap_values(X, check_additivity=False)).reshape(n, f)
            por_classe[k] += taxa * v
            esperado[k] += taxa * float(np.ravel(ex.expected_value)[0])
            soma_arvores[:, k] += taxa * arvore.predict(X)
            if progresso and (i + 1) % 100 == 0:
                progresso(f"  classe {k + 1}/{n_cls}: {i + 1}/{n_est} árvores ({time.perf_counter() - t0:.0f}s)")
    # escore inicial = decision_function - contribuição das árvores (constante entre as amostras)
    base = np.asarray(modelo.decision_function(X)) - soma_arvores
    if base.shape[1] != n_cls:
        raise ValueError(f"decision_function devolveu {base.shape}; esperava {n_cls} colunas")
    if np.ptp(base, axis=0).max() > 1e-6:
        raise ValueError("o escore inicial do GBT não é constante entre as amostras")
    return por_classe, esperado + base.mean(axis=0)


def mean_abs_importance(valores_classe: np.ndarray) -> np.ndarray:
    """|SHAP| médio de cada feature, para uma matriz (amostras, features)."""
    return np.abs(np.asarray(valores_classe)).mean(axis=0)


def top_terms(valores_classe: np.ndarray, nomes, k: int = 20) -> list[dict]:
    """Os ``k`` termos de maior |SHAP| médio, em ordem decrescente."""
    peso = mean_abs_importance(valores_classe)
    ordem = np.argsort(peso)[::-1][:k]
    return [{"term": str(nomes[i]), "mean_abs_shap": float(peso[i])} for i in ordem]


def additivity_error(por_classe: np.ndarray, esperado, saida_modelo) -> float:
    """Maior erro absoluto entre (valor esperado + soma dos SHAP) e a saída do modelo.

    ``por_classe``: (classes, amostras, features); ``esperado``: (classes,);
    ``saida_modelo``: (amostras, classes) no mesmo espaço do SHAP (probabilidade no
    Random Forest; log-odds no Gradient Boosting).
    """
    reconstruido = np.asarray(por_classe).sum(axis=2).T + np.asarray(esperado, dtype=float)[None, :]
    return float(np.max(np.abs(reconstruido - np.asarray(saida_modelo, dtype=float))))


def save_shap_bar(valores_classe: np.ndarray, nomes, titulo: str, caminho, k: int = 20) -> Path:
    """Barras horizontais dos ``k`` termos de maior |SHAP| médio."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    termos = top_terms(valores_classe, nomes, k)
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    pos = np.arange(len(termos))[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(pos, [t["mean_abs_shap"] for t in termos])
    plt.yticks(pos, [t["term"] for t in termos])
    plt.xlabel("|SHAP| médio")
    plt.title(titulo)
    plt.tight_layout()
    plt.savefig(caminho, dpi=150)
    plt.close()
    return caminho
