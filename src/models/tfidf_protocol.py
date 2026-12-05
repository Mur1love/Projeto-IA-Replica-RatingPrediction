from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.svm import SVC, LinearSVC

from src.models.article_protocol import compute_fold_metrics, diagnostic_scores
from src.models.svm import ensure_tfidf
from src.preprocessing.embedding import (
    TEST_LABELS_FILE,
    TEST_MATRIX_FILE,
    TRAIN_LABELS_FILE,
    TRAIN_MATRIX_FILE,
    load_matrix,
)

SCORING = "f1_macro"
N_SPLITS = 5
CV_SHUFFLE = True
CV_SEED = 42
DEFAULT_SEED = 42
DEFAULT_N_ITER = 10
MIN_SAMPLE = 100

MODEL_NAMES = ("xgboost", "svm", "random_forest", "gradient_boosting")


# --- dados ------------------------------------------------------------------
@dataclass
class TfidfData:
    x_train: sp.csr_matrix
    y_train: np.ndarray
    x_test: sp.csr_matrix
    y_test: np.ndarray
    sample_n: int | None = None

    @property
    def n_features(self) -> int:
        return int(self.x_train.shape[1])


def load_tfidf_data(
    processed_dir: str | Path,
    *,
    train_csv: str | Path | None = None,
    test_csv: str | Path | None = None,
) -> TfidfData:
    """Carrega as matrizes ``.npz`` e os rótulos ``.npy`` de ``processed_dir``.

    Se faltar algum artefato e ``train_csv``/``test_csv`` forem informados, gera o
    TF-IDF antes (``ensure_tfidf``). Sem os CSVs, falta de arquivo é um erro claro.
    """
    pasta = Path(processed_dir)
    if train_csv is not None and test_csv is not None:
        ensure_tfidf(train_csv, test_csv, pasta)
    arquivos = [TRAIN_MATRIX_FILE, TEST_MATRIX_FILE, TRAIN_LABELS_FILE, TEST_LABELS_FILE]
    faltando = [a for a in arquivos if not (pasta / a).is_file()]
    if faltando:
        raise FileNotFoundError(
            f"artefatos TF-IDF ausentes em {pasta}: {faltando}. "
            "Gere-os com `python -m src.preprocessing.embedding` ou informe os CSVs."
        )
    x_tr, x_te = load_matrix(pasta / TRAIN_MATRIX_FILE), load_matrix(pasta / TEST_MATRIX_FILE)
    y_tr, y_te = np.load(pasta / TRAIN_LABELS_FILE), np.load(pasta / TEST_LABELS_FILE)
    if x_tr.shape[0] != len(y_tr) or x_te.shape[0] != len(y_te):
        raise ValueError("matrizes e rótulos TF-IDF com números de linhas diferentes")
    if x_tr.shape[1] != x_te.shape[1]:
        raise ValueError("treino e teste TF-IDF com números de colunas diferentes")
    return TfidfData(x_tr, y_tr, x_te, y_te)


def _stratified_rows(y: np.ndarray, n: int, seed: int) -> np.ndarray:
    if n >= len(y):
        return np.arange(len(y))
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    return np.sort(idx)


def subsample(data: TfidfData, n: int, seed: int = DEFAULT_SEED) -> TfidfData:
    """Modo rápido: ``n`` linhas de treino e ``n/4`` de teste, estratificadas por rating."""
    if n < MIN_SAMPLE:
        raise ValueError(f"sample_n deve ser >= {MIN_SAMPLE}")
    i_tr = _stratified_rows(data.y_train, n, seed)
    i_te = _stratified_rows(data.y_test, max(n // 4, 5), seed)
    return TfidfData(
        data.x_train[i_tr], data.y_train[i_tr], data.x_test[i_te], data.y_test[i_te], sample_n=n
    )


# --- modelos ----------------------------------------------------------------
@dataclass(frozen=True)
class TfidfModelSpec:
    name: str
    build_estimator: Callable[[int], BaseEstimator]
    param_distributions: Mapping[str, Sequence[Any]]


def _build_svm(seed: int) -> BaseEstimator:
    return SVC(random_state=seed)


def _build_linear_svc(seed: int) -> BaseEstimator:
    # max_iter alto: com ~28 mil colunas esparsas o padrão (1000) costuma não convergir.
    return LinearSVC(random_state=seed, max_iter=10000)


def _build_rf(seed: int) -> BaseEstimator:
    return RandomForestClassifier(random_state=seed, n_jobs=1)


def _build_gbt(seed: int) -> BaseEstimator:
    from src.models.gradient_boosting import build_gradient_boosting

    return build_gradient_boosting(seed)


def _build_xgb(seed: int) -> BaseEstimator:
    from xgboost import XGBClassifier  # import tardio: só quem usa XGBoost precisa dele

    return XGBClassifier(random_state=seed, n_jobs=1)


# Grids reduzidos para ~28 mil colunas esparsas.
SVM_GRID = {"kernel": ["linear"], "C": [0.1, 0.3, 1.0, 3.0]}
# Issue 35: LinearSVC (rápido, minutos) sintoniza só a regularização C, com penalidade L2.
LINEAR_SVC_GRID = {"C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0], "penalty": ["l2"]}
RF_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 30],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt", 0.5],
    "class_weight": [None, "balanced"],
}
GBT_GRID = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.1, 0.2],
    "max_depth": [3, 5, 8],
    "max_features": ["sqrt", 0.05],
}
XGB_GRID = {
    "n_estimators": [100, 200, 300],
    "learning_rate": [0.05, 0.1, 0.2],
    "max_depth": [6, 10],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.6, 1.0],
    # Issue 34: regularização L1/L2 (evita overfitting em texto esparso) e o
    # algoritmo de construção das árvores fixado ("hist", padrão do xgboost 3.x).
    "reg_alpha": [0, 0.1, 1],
    "reg_lambda": [1, 1.5, 2],
    "tree_method": ["hist"],
}

MODELS: dict[str, TfidfModelSpec] = {
    "svm": TfidfModelSpec("svm", _build_svm, SVM_GRID),
    "random_forest": TfidfModelSpec("random_forest", _build_rf, RF_GRID),
    "gradient_boosting": TfidfModelSpec("gradient_boosting", _build_gbt, GBT_GRID),
    "xgboost": TfidfModelSpec("xgboost", _build_xgb, XGB_GRID),
}


# O SVM linear da Tarefa 19 não entra em MODELS para não alterar o "svm" (SVC) das
# tarefas anteriores nem a CLI ``train_tfidf_model``; o notebook usa esta spec direto.
LINEAR_SVC_SPEC = TfidfModelSpec("linear_svc", _build_linear_svc, LINEAR_SVC_GRID)


# --- protocolo --------------------------------------------------------------
def build_cv(n_splits: int = N_SPLITS) -> StratifiedKFold:
    """``StratifiedKFold(n_splits, shuffle=True, random_state=42)``."""
    return StratifiedKFold(n_splits=n_splits, shuffle=CV_SHUFFLE, random_state=CV_SEED)


def run_tfidf_protocol(
    spec: TfidfModelSpec,
    data: TfidfData,
    *,
    n_iter: int = DEFAULT_N_ITER,
    n_splits: int = N_SPLITS,
    seed: int = DEFAULT_SEED,
    n_jobs: int | None = 1,
) -> dict[str, Any]:
    """Busca em CV só no treino, refit no treino completo e avaliação no teste oficial."""
    contagens = np.bincount(data.y_train)
    contagens = contagens[contagens > 0]
    if contagens.min() < n_splits:
        raise ValueError(
            f"há classe com {int(contagens.min())} exemplos no treino, menos que n_splits={n_splits}"
        )

    search = RandomizedSearchCV(
        spec.build_estimator(seed),
        param_distributions=dict(spec.param_distributions),
        n_iter=n_iter,
        scoring=SCORING,
        cv=build_cv(n_splits),
        random_state=seed,
        n_jobs=n_jobs,
        refit=True,
    )
    t0 = time.perf_counter()
    search.fit(data.x_train, data.y_train)  # refit automático no treino completo
    t_search = time.perf_counter() - t0

    model = search.best_estimator_
    t1 = time.perf_counter()
    pred = model.predict(data.x_test)
    metrics = compute_fold_metrics(data.y_test, pred, diagnostic_scores(model, data.x_test))
    t_eval = time.perf_counter() - t1

    idx = search.best_index_
    return {
        "model": spec.name,
        "features": "tfidf",
        "protocol": {
            "cv": f"StratifiedKFold(n_splits={n_splits}, shuffle=True, random_state={CV_SEED})",
            "cv_stratified_by": "rating (label 0..4), somente no treino",
            "search": "RandomizedSearchCV",
            "scoring": SCORING,
            "refit": "melhor modelo reajustado no treino completo",
            "evaluation": "teste oficial (tfidf_test.npz), uma única vez",
            "seed": seed,
            "n_iter_requested": int(n_iter),
            "n_candidates_evaluated": len(search.cv_results_["params"]),
            "n_jobs": n_jobs,
        },
        "data": {
            "n_train": int(data.x_train.shape[0]),
            "n_test": int(data.x_test.shape[0]),
            "n_features": data.n_features,
            "sample_n": data.sample_n,
        },
        "param_grid": {k: list(v) for k, v in spec.param_distributions.items()},
        "best_params": dict(search.best_params_),
        "cv_f1_macro": {
            "mean": float(search.best_score_),
            "std": float(search.cv_results_["std_test_score"][idx]),
        },
        "test_metrics": metrics,
        "timing_seconds": {"search_and_refit": round(t_search, 3), "evaluation": round(t_eval, 3)},
        "sklearn_version": sklearn.__version__,
    }


def save_result(result: Mapping[str, Any], output_dir: str | Path) -> Path:
    """Grava ``<output_dir>/metrics/<modelo>_tfidf_cv.json``."""
    path = Path(output_dir) / "metrics" / f"{result['model']}_tfidf_cv.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path
