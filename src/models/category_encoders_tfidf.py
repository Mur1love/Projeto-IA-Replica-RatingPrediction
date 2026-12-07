"""Experimento complementar (Issue #41 / Tarefa 23): encoders da ``categoria``.

O protocolo fiel ao artigo mantém a variável categórica ``categoria`` fora de
``X``; aqui avaliamos o efeito de combiná-la à matriz TF-IDF com diferentes
encoders: OneHotEncoder, OrdinalEncoder e TargetEncoder (este último com
cross-fitting interno por fold para evitar data leakage). O TF-IDF puro segue
como baseline comparável: mesmo modelo (LinearSVC), mesmo grid e mesmo CV da
Tarefa 16 (`src.models.tfidf_protocol`).

Uso: python -m src.models.category_encoders_tfidf [--train CSV] [--test CSV]
     [--processed-dir DIR] [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)
from sklearn.svm import LinearSVC

from src.models.tfidf_protocol import LINEAR_SVC_GRID, load_tfidf_data
from src.preprocessing.embedding import (
    STATS_FILE,
    TEST_MATRIX_FILE,
    TEXT_COL,
    TRAIN_MATRIX_FILE,
    load_matrix,
)
from src.preprocessing.normalization import normalize_dataframe

CATEGORY_COL = "categoria"
# Ordem fixa de comparação: "tfidf" primeiro (baseline sem a categórica).
ENCODERS = ("tfidf", "onehot", "ordinal", "target")


def _encoder(name: str, seed: int = 42):
    """Cria o encoder pelo nome; desconhecidos são rejeitados cedo."""
    if name == "onehot":
        # handle_unknown="ignore": categorias inéditas no teste viram vetor nulo.
        # sparse_output=False: poucas colunas (<= 10 categorias), resultado denso
        # é pequeno e volta a CSR em `_fit_encode`.
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    if name == "ordinal":
        # Categorias inéditas viram -1; a padronização vem depois, no `_fit_encode`.
        return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    if name == "target":
        # Cross-fitting interno semeado: sem isso o fit_transform embaralha os
        # folds com random_state=None e o resultado não é reprodutível.
        return TargetEncoder(cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed))
    raise ValueError(f"encoder desconhecido: {name!r}; esperado um de {ENCODERS[1:]}")


def _fit_encode(name: str, cat_train: np.ndarray, y_train: np.ndarray,
                cat_valid: np.ndarray | None = None, *, seed: int = 42):
    """Retorna matriz treino (cross-fit para TargetEncoder) e validação/teste."""
    if name == "tfidf":
        return None, None
    enc = _encoder(name, seed=seed)
    train_2d = cat_train.reshape(-1, 1)
    if name == "target":
        # fit_transform realiza cross-fitting dentro do fold; evita memorizar
        # a própria observação ao produzir as features do treino.
        z_train = enc.fit_transform(train_2d, y_train)
    else:
        z_train = enc.fit_transform(train_2d)  # y é ignorado por onehot/ordinal
    z_valid = enc.transform(cat_valid.reshape(-1, 1)) if cat_valid is not None else None
    if name == "ordinal":
        # Codifica primeiro (incluindo categorias inéditas como -1) e só então
        # padroniza com estatísticas do treino do fold.
        scaler = StandardScaler()
        z_train = scaler.fit_transform(z_train)
        z_valid = scaler.transform(z_valid) if z_valid is not None else None
    return sp.csr_matrix(z_train), (sp.csr_matrix(z_valid) if z_valid is not None else None)


def _augment(x: sp.csr_matrix, encoded: sp.csr_matrix | None) -> sp.csr_matrix:
    return x if encoded is None else sp.hstack([x, encoded], format="csr")


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "Acc±1": float(np.mean(np.abs(y_true - y_pred) <= 1)),
    }


def evaluate_encoder(name: str, x_train: sp.csr_matrix, y_train: np.ndarray,
                     cat_train: np.ndarray, x_test: sp.csr_matrix,
                     y_test: np.ndarray, cat_test: np.ndarray, *, seed: int = 42) -> dict[str, Any]:
    """Busca C por F1 macro em CV, refit e mede uma vez no teste oficial."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_scores: dict[float, list[float]] = {float(c): [] for c in LINEAR_SVC_GRID["C"]}
    start = time.perf_counter()
    for train_idx, valid_idx in cv.split(x_train, y_train):
        z_tr, z_va = _fit_encode(name, cat_train[train_idx], y_train[train_idx], cat_train[valid_idx])
        x_tr = _augment(x_train[train_idx], z_tr)
        x_va = _augment(x_train[valid_idx], z_va)
        for c in fold_scores:
            model = LinearSVC(C=c, penalty="l2", random_state=seed, max_iter=10000)
            model.fit(x_tr, y_train[train_idx])
            pred = model.predict(x_va)
            fold_scores[c].append(float(f1_score(y_train[valid_idx], pred,
                                                  average="macro", zero_division=0)))
    best_c = max(fold_scores, key=lambda c: (np.mean(fold_scores[c]), -c))

    z_train, z_test = _fit_encode(name, cat_train, y_train, cat_test)
    xtr = _augment(x_train, z_train)
    xte = _augment(x_test, z_test)
    best = LinearSVC(C=best_c, penalty="l2", random_state=seed, max_iter=10000)
    best.fit(xtr, y_train)  # refit em todo o treino; TargetEncoder cross-fit no treino
    pred = best.predict(xte)
    elapsed = time.perf_counter() - start
    protocol = {"cv": f"StratifiedKFold(n_splits=5, shuffle=True, random_state={seed})",
                "scoring": "f1_macro", "refit": "LinearSVC reajustado no treino completo",
                "test": "holdout oficial; uma única avaliação"}
    if name == "target":
        protocol["target_encoder"] = ("fit_transform apenas no treino de cada fold "
                                      "(cross-fitting interno semeado com a mesma seed); "
                                      "transform na validação/teste")
    if name == "ordinal":
        protocol["ordinal_scaling"] = "StandardScaler ajustado apenas no treino de cada fold"
    return {
        "encoder": name,
        "model": "LinearSVC",
        "best_params": {"C": best_c, "penalty": "l2"},
        "cv_f1_macro": {"mean": float(np.mean(fold_scores[best_c])),
                        "std": float(np.std(fold_scores[best_c], ddof=1))},
        "cv_candidates": {str(c): {"mean": float(np.mean(v)),
                                    "std": float(np.std(v, ddof=1))} for c, v in fold_scores.items()},
        "test_metrics": _metrics(y_test, pred),
        "data": {"n_train": int(len(y_train)), "n_test": int(len(y_test)),
                 "tfidf_features": int(x_train.shape[1]),
                 "total_features": int(xtr.shape[1])},
        "protocol": protocol,
        "elapsed_seconds": round(elapsed, 3), "sklearn_version": sklearn.__version__,
    }


def load_aligned_categories(train_csv: str | Path, test_csv: str | Path,
                            processed_dir: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Extrai ``categoria`` alinhada linha a linha com as matrizes TF-IDF.

    Reaplica exatamente o mesmo descarte de textos vazios usado na geração dos
    artefatos (mesma chamada de `normalize_dataframe` de
    `src/preprocessing/embedding.py`, com os kwargs registrados em
    ``tfidf_stats.json``) e valida o total de linhas contra as próprias
    matrizes, interrompendo em caso de desalinhamento.
    """
    pasta = Path(processed_dir)
    stats_path = pasta / STATS_FILE
    normalize_kwargs: dict[str, Any] = {}
    if stats_path.is_file():
        normalize_kwargs = json.loads(stats_path.read_text(encoding="utf-8")).get("normalization", {})

    def _extract(csv: str | Path) -> np.ndarray:
        bruto = pd.read_csv(csv, usecols=[TEXT_COL, CATEGORY_COL])
        df = normalize_dataframe(bruto, TEXT_COL, empty="drop", **normalize_kwargs)
        return df[CATEGORY_COL].to_numpy()

    cat_train, cat_test = _extract(train_csv), _extract(test_csv)
    n_train = load_matrix(pasta / TRAIN_MATRIX_FILE).shape[0]
    n_test = load_matrix(pasta / TEST_MATRIX_FILE).shape[0]
    if len(cat_train) != n_train or len(cat_test) != n_test:
        raise ValueError(
            "desalinhamento entre categorias e matrizes TF-IDF: "
            f"treino tem {len(cat_train)} categorias para {n_train} linhas; "
            f"teste tem {len(cat_test)} para {n_test}. "
            "Verifique o descarte de textos vazios e os artefatos de TF-IDF."
        )
    return cat_train, cat_test


def run_experiment(train_csv: str | Path, test_csv: str | Path,
                   processed_dir: str | Path, output_dir: str | Path) -> pd.DataFrame:
    data = load_tfidf_data(processed_dir)
    cat_train, cat_test = load_aligned_categories(train_csv, test_csv, processed_dir)
    if len(cat_train) != len(data.y_train) or len(cat_test) != len(data.y_test):
        raise ValueError("categorias e rótulos TF-IDF não estão alinhados")
    results = [evaluate_encoder(n, data.x_train, data.y_train, cat_train,
                                data.x_test, data.y_test, cat_test) for n in ENCODERS]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "category_encoder_tfidf.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rows = [{"encoder": r["encoder"], "cv_f1_macro": r["cv_f1_macro"]["mean"],
             **r["test_metrics"], "best_C": r["best_params"]["C"]} for r in results]
    table = pd.DataFrame(rows)
    table.to_csv(out / "category_encoder_tfidf.csv", index=False)
    return table


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", default="data/raw/train.csv")
    p.add_argument("--test", default="data/raw/test.csv")
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--output-dir", default="results/metrics")
    a = p.parse_args(argv)
    print(run_experiment(a.train, a.test, a.processed_dir, a.output_dir).to_string(index=False))


if __name__ == "__main__":
    main()
