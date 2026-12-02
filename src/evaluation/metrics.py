"""Métricas de avaliação: baseline (Issue 7), classificação e tolerância ordinal.

Convenção: ``y_true``/``y_pred`` são labels 0..4 (``encode_rating``); o erro em
estrelas usa ratings 1..5 (``rating = label + 1``). Como as distâncias são
diferenças, o deslocamento de +1 não altera ``|y_real - y_pred|``.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    roc_auc_score,
)

_VALID_LABELS = (0, 1, 2, 3, 4)
_POSITIVE_LABELS = (3, 4)  # 4 e 5 estrelas = classe positiva da AUC binarizada do artigo
MAX_STAR_ERROR = 4  # |5 - 1|: maior erro possível por avaliação


def _as_label_array(valores, nome: str) -> np.ndarray:
    arr = np.asarray(valores)
    if arr.size == 0:
        raise ValueError(f"{nome}: vetor vazio")
    if arr.dtype.kind == "f":
        if not np.isfinite(arr).all():
            raise ValueError(f"{nome}: há valores ausentes (NaN/inf)")
        if not (arr == np.floor(arr)).all():
            raise ValueError(f"{nome}: há valores não inteiros")
    try:
        arr = arr.astype(np.int64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{nome}: esperado inteiros 0..4") from exc
    invalidos = np.unique(arr[~np.isin(arr, list(_VALID_LABELS))])
    if invalidos.size:
        raise ValueError(f"{nome}: labels fora de 0..4: {invalidos[:5].tolist()}")
    return arr


def compute_metrics(y_true_labels: np.ndarray, y_pred_labels: np.ndarray) -> dict[str, float]:
    """Acurácia e F1-macro sobre labels 0..4; MAE/RMSE sobre ratings 1..5.

    MAE/RMSE usam a escala original do usuário (rating = label + 1), pois o
    artigo avalia erro em estrelas. Levanta ``ValueError`` se tamanhos
    divergirem ou labels fora de 0..4.
    """
    y_true = _as_label_array(y_true_labels, "y_true")
    y_pred = _as_label_array(y_pred_labels, "y_pred")
    if y_true.shape != y_pred.shape:
        raise ValueError(f"tamanhos diferentes: {y_true.shape} vs {y_pred.shape}")

    # Ratings na escala 1..5 para erro em estrelas.
    r_true = (y_true + 1).astype(np.float64)
    r_pred = (y_pred + 1).astype(np.float64)

    mse = float(mean_squared_error(r_true, r_pred))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "mae": float(mean_absolute_error(r_true, r_pred)),
        "rmse": float(np.sqrt(mse)),
    }


def majority_class_label(y_train_labels: np.ndarray) -> int:
    """Moda dos labels de treino; empate desempatado pelo menor label."""
    arr = _as_label_array(y_train_labels, "y_train")
    counts = np.bincount(arr, minlength=5)
    return int(np.argmax(counts))


def predict_majority(y_train_labels: np.ndarray, n: int) -> np.ndarray:
    """Vetor de tamanho ``n`` preenchido com a classe majoritária do treino."""
    if int(n) < 0:
        raise ValueError(f"n deve ser >= 0, recebi {n}")
    moda = majority_class_label(y_train_labels)
    return np.full(int(n), moda, dtype=np.int64)


def _validated_pair(y_true_labels, y_pred_labels) -> tuple[np.ndarray, np.ndarray]:
    y_true = _as_label_array(y_true_labels, "y_true")
    y_pred = _as_label_array(y_pred_labels, "y_pred")
    if y_true.shape != y_pred.shape:
        raise ValueError(f"tamanhos diferentes: {y_true.shape} vs {y_pred.shape}")
    return y_true, y_pred


def compute_classification_metrics(y_true_labels, y_pred_labels) -> dict:
    """Métricas de classificação multiclasse (estrelas 1 a 5).

    Retorna ``accuracy``, ``f1_macro``, ``f1_weighted``, ``precision_macro``,
    ``recall_macro`` (todas em [0, 1]) e ``per_class``: dicionário com chaves
    ``1``..``5`` (estrelas), cada uma com ``precision``, ``recall``, ``f1`` e
    ``support``. Classes sem predição ou sem exemplos recebem 0 (sem aviso),
    mantendo as 5 linhas sempre presentes.
    """
    y_true, y_pred = _validated_pair(y_true_labels, y_pred_labels)
    labels = list(_VALID_LABELS)

    def _avg(average: str):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=average, zero_division=0
        )
        return float(p), float(r), float(f)

    p_macro, r_macro, f_macro = _avg("macro")
    _, _, f_weighted = _avg("weighted")
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    per_class = {
        lab + 1: {
            "precision": float(p[i]),
            "recall": float(r[i]),
            "f1": float(f[i]),
            "support": int(s[i]),
        }
        for i, lab in enumerate(labels)
    }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": f_macro,
        "f1_weighted": f_weighted,
        "precision_macro": p_macro,
        "recall_macro": r_macro,
        "per_class": per_class,
    }


def compute_adjacent_accuracy(y_true_labels, y_pred_labels, tolerance: int = 1) -> float:
    """Acurácia adjacente: ``Acc±k = P(|y_real - y_pred| <= k)``, com k = 1 por padrão.

    ``tolerance=0`` equivale à acurácia exata; ``tolerance >= 4`` vale 1.0.
    """
    if int(tolerance) != tolerance or tolerance < 0:
        raise ValueError(f"tolerance deve ser inteiro >= 0, recebi {tolerance}")
    y_true, y_pred = _validated_pair(y_true_labels, y_pred_labels)
    return float(np.mean(np.abs(y_true - y_pred) <= tolerance))


def compute_distance_metrics(y_true_labels, y_pred_labels) -> dict[str, float]:
    """Distâncias de Manhattan (L1) e Euclidiana (L2) entre o vetor real e o predito.

    Calculadas na escala de 1 a 5 estrelas sobre os ``n`` exemplos:

    * ``manhattan``  = sum(|y_real - y_pred|)           (L1; ``manhattan / n`` = MAE)
    * ``euclidean``  = sqrt(sum((y_real - y_pred)**2))  (L2; ``euclidean / sqrt(n)`` = RMSE)
    * ``manhattan_norm`` = manhattan / (4 n)             em [0, 1]
    * ``euclidean_norm`` = euclidean / (4 sqrt(n))       em [0, 1]

    As versões normalizadas dividem pelo pior caso (erro de 4 estrelas em todos
    os exemplos), o que permite comparar bases de tamanhos diferentes.
    """
    y_true, y_pred = _validated_pair(y_true_labels, y_pred_labels)
    n = y_true.size
    diff = (y_true - y_pred).astype(np.float64)
    manhattan = float(np.abs(diff).sum())
    euclidean = float(np.sqrt((diff**2).sum()))
    return {
        "manhattan": manhattan,
        "euclidean": euclidean,
        "manhattan_norm": manhattan / (MAX_STAR_ERROR * n),
        "euclidean_norm": euclidean / (MAX_STAR_ERROR * np.sqrt(n)),
    }


def compute_binary_auc(y_true_labels, y_pred_labels) -> float:
    """AUC binarizada do artigo (4–5 estrelas vs. 1–3) a partir de predições de classe.

    Devolve ``nan`` se ``y_true`` tiver uma só classe binária (AUC indefinida).
    """
    y_true, y_pred = _validated_pair(y_true_labels, y_pred_labels)
    b_true = np.isin(y_true, _POSITIVE_LABELS).astype(int)
    b_pred = np.isin(y_pred, _POSITIVE_LABELS).astype(int)
    if b_true.min() == b_true.max():
        return float("nan")
    return float(roc_auc_score(b_true, b_pred))


def compute_all_metrics(y_true_labels, y_pred_labels) -> dict:
    """Tudo junto: ``compute_metrics`` (accuracy, f1_macro, MAE, RMSE) + classificação,
    acurácia adjacente (``accuracy_adjacent``), distâncias L1/L2 e AUC binarizada (``auc``).

    Mantém MAE, RMSE e AUC calculados em conjunto com as métricas novas, para
    comparabilidade com o artigo.
    """
    out = compute_metrics(y_true_labels, y_pred_labels)
    out.update(compute_classification_metrics(y_true_labels, y_pred_labels))
    out["accuracy_adjacent"] = compute_adjacent_accuracy(y_true_labels, y_pred_labels)
    out.update(compute_distance_metrics(y_true_labels, y_pred_labels))
    out["auc"] = compute_binary_auc(y_true_labels, y_pred_labels)
    return out
