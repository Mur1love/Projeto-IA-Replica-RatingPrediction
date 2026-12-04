"""Gera os artefatos da Tarefa 18 (Issue 34) localmente, equivalente às células 5–6
do ``notebooks/xgboost_tfidf_colab.ipynb``.

Reaproveita a busca já concluída (``results/metrics/xgboost_tfidf_cv.json``, do
``scripts/train_tfidf_model.py``) e refaz o restante do pipeline do notebook:

    refit no treino completo -> folds (CSV) -> teste oficial -> JSON completo
    -> matriz de confusão 5x5 -> modelo .joblib -> SHAP (TreeExplainer)

Saídas (mesmas da célula 7 do notebook)::

    results/metrics/xgboost_tfidf.json
    results/metrics/xgboost_tfidf_folds.csv
    results/figures/confusion_matrix_xgboost_tfidf.png
    results/figures/confusion_heatmap_xgboost_tfidf.png
    results/figures/shap_xgboost_tfidf_global_bar.png
    results/figures/shap_xgboost_tfidf_classe_{1..5}.png
    results/models/xgboost_tfidf_best.joblib
    results/models/shap_xgboost_tfidf_values.joblib

Exemplo::

    python scripts/generate_xgboost_tfidf_artifacts.py            # completo (~1 h)
    python scripts/generate_xgboost_tfidf_artifacts.py --skip-shap  # sem SHAP
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # execução sem display (nohup/terminal)

import joblib
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.article_protocol import (  # noqa: E402
    compute_fold_metrics,
    diagnostic_scores,
)
from src.models.tfidf_protocol import (  # noqa: E402
    DEFAULT_SEED,
    MODELS,
    XGB_GRID,
    build_cv,
    load_tfidf_data,
)
from src.models.xgboost import ARTICLE_TABLE3  # noqa: E402
from src.evaluation.metrics import compute_all_metrics  # noqa: E402
from src.evaluation.plots import (  # noqa: E402
    save_confusion_heatmap,
    save_confusion_matrix,
)

RAIZ = Path(__file__).resolve().parents[1]
SHAP_SAMPLE_N = 1000  # avaliações estratificadas do teste p/ SHAP (limite de RAM)


def _fit_fold(fold: int, x_tr, y_tr, x_te, y_te, best_params: dict, seed: int) -> dict:
    """Refaz o melhor conjunto de parâmetros em um fold do CV (célula 5)."""
    dobra = clone(MODELS["xgboost"].build_estimator(seed)).set_params(**best_params)
    dobra.fit(x_tr, y_tr)
    pred_dobra = dobra.predict(x_te)
    return {
        "fold": fold,
        "n_train": int(x_tr.shape[0]),
        "n_test": int(x_te.shape[0]),
        **compute_fold_metrics(y_te, pred_dobra, diagnostic_scores(dobra, x_te)),
    }


def _json_ok(obj):
    """Serialização segura: numpy -> nativo, NaN -> None (como na célula 5)."""
    if isinstance(obj, dict):
        return {str(k): _json_ok(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_ok(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return None if obj != obj else float(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def _barra_shap(valores_classe, titulo: str, caminho: Path, nomes: np.ndarray, k: int = 20) -> None:
    """Gráfico de barras com os k termos de maior |SHAP| médio (célula 6)."""
    import matplotlib.pyplot as plt

    peso = np.abs(valores_classe).mean(axis=0)
    ordem = np.argsort(peso)[::-1][:k]
    plt.figure(figsize=(8, 6))
    plt.barh(np.arange(len(ordem))[::-1], peso[ordem])
    plt.yticks(np.arange(len(ordem))[::-1], [nomes[i] for i in ordem])
    plt.xlabel("|SHAP| médio")
    plt.title(titulo)
    plt.tight_layout()
    plt.savefig(caminho, dpi=150)
    plt.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Artefatos da Tarefa 18 (XGBoost + TF-IDF) a partir da busca já concluída."
    )
    p.add_argument("--processed-dir", type=Path, default=RAIZ / "data" / "processed",
                   help="pasta com tfidf_train.npz, tfidf_test.npz e os .npy")
    p.add_argument("--search-json", type=Path,
                   default=RAIZ / "results" / "metrics" / "xgboost_tfidf_cv.json",
                   help="JSON da busca concluída (best_params, cv e timing)")
    p.add_argument("--shap-sample-n", type=int, default=SHAP_SAMPLE_N,
                   help=f"amostra estratificada do teste para SHAP (padrão: {SHAP_SAMPLE_N})")
    p.add_argument("--n-jobs", type=int, default=2,
                   help="fits de fold em paralelo (padrão: 2; cada fit consome pouca RAM)")
    p.add_argument("--skip-shap", action="store_true", help="pula a etapa de SHAP")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    t_artefatos = time.perf_counter()
    seed = DEFAULT_SEED
    pasta_metrics = RAIZ / "results" / "metrics"
    pasta_figures = RAIZ / "results" / "figures"
    pasta_models = RAIZ / "results" / "models"
    for pasta in (pasta_metrics, pasta_figures, pasta_models):
        pasta.mkdir(parents=True, exist_ok=True)

    # --- busca já concluída (fonte de best_params, cv e timing) ----------------
    if not args.search_json.is_file():
        raise SystemExit(
            f"busca não encontrada: {args.search_json}\n"
            "rode antes: python scripts/train_tfidf_model.py --model xgboost"
        )
    busca = json.loads(args.search_json.read_text(encoding="utf-8"))
    best_params = busca["best_params"]
    print("melhores parâmetros (da busca concluída):", best_params, flush=True)

    # --- dados e refit no treino completo --------------------------------------
    dados = load_tfidf_data(args.processed_dir)
    modelo = MODELS["xgboost"].build_estimator(seed).set_params(**best_params)
    t0 = time.perf_counter()
    modelo.fit(dados.x_train, dados.y_train)
    print(f"refit no treino completo: {time.perf_counter() - t0:.1f}s", flush=True)

    # --- CSV por fold: mesmos folds do CV, refazendo os melhores parâmetros -----
    cv = build_cv(5)
    jobs = [
        delayed(_fit_fold)(i, dados.x_train[tr], dados.y_train[tr],
                           dados.x_train[te], dados.y_train[te], best_params, seed)
        for i, (tr, te) in enumerate(cv.split(dados.x_train, dados.y_train), start=1)
    ]
    folds_df = pd.DataFrame(Parallel(n_jobs=args.n_jobs)(jobs))
    folds_df.to_csv(pasta_metrics / "xgboost_tfidf_folds.csv", index=False)
    print(folds_df.to_string(index=False), flush=True)

    # --- teste oficial, uma única vez -------------------------------------------
    t1 = time.perf_counter()
    pred_teste = modelo.predict(dados.x_test)
    t_eval = time.perf_counter() - t1
    metricas = compute_fold_metrics(dados.y_test, pred_teste,
                                    diagnostic_scores(modelo, dados.x_test))
    classificacao = compute_all_metrics(dados.y_test, pred_teste)

    comparacao = {}
    for m, (media_artigo, desvio_artigo) in ARTICLE_TABLE3.items():
        comparacao[m] = {
            "artigo_media": media_artigo,
            "artigo_std": desvio_artigo,
            "replica": metricas[m],
            "delta_replica_menos_artigo": metricas[m] - media_artigo,
        }

    payload = {
        "model": "xgboost",
        "features": "tfidf",
        "protocol": {
            "search": "RandomizedSearchCV", "scoring": "f1_macro",
            "cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
            "cv_stratified_by": "rating (label 0..4), somente no treino",
            "refit": "melhor modelo reajustado no treino completo",
            "evaluation": "teste oficial (tfidf_test.npz), uma única vez",
            "n_iter_requested": busca["protocol"]["n_iter_requested"],
            "n_candidates_evaluated": busca["protocol"]["n_candidates_evaluated"],
            "seed": seed, "n_jobs": busca["protocol"]["n_jobs"],
            "device": "cpu",
            "search_source": (
                f"{args.search_json} (busca executada localmente via "
                "scripts/train_tfidf_model.py --model xgboost); este script refaz "
                "refit, folds, teste oficial, figuras e SHAP"
            ),
        },
        "data": {"n_train": int(dados.x_train.shape[0]), "n_test": int(dados.x_test.shape[0]),
                 "n_features": int(dados.x_train.shape[1]), "sample_n": None},
        "param_grid": {k: list(v) for k, v in XGB_GRID.items()},
        "best_params": best_params,
        "cv_f1_macro": busca["cv_f1_macro"],
        "test_metrics": metricas,
        "classification": classificacao,
        "comparison_with_article_table3": comparacao,
        "comparison_note": ("XGBoost TF-IDF (esta tarefa) vs. XGBoost 58 features da Tabela 3 "
                            "(menor é melhor em MAE/RMSE; maior é melhor em AUC)"),
        "folds_mean": {m: float(folds_df[m].mean())
                       for m in ("mae", "rmse", "f1_macro", "accuracy", "auc", "auc_scores")
                       if m in folds_df.columns},
        "versions": {"sklearn": sklearn.__version__,
                     "xgboost": __import__("xgboost").__version__,
                     "xgboost_params_tree_method": best_params.get("tree_method", "hist")},
        "timing_seconds": {
            "search_and_refit": busca["timing_seconds"]["search_and_refit"],
            "evaluation": round(t_eval, 3),
            "folds_and_artifacts": round(time.perf_counter() - t_artefatos, 3),
        },
    }
    (pasta_metrics / "xgboost_tfidf.json").write_text(
        json.dumps(_json_ok(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    save_confusion_matrix(dados.y_test, pred_teste,
                          pasta_figures / "confusion_matrix_xgboost_tfidf.png",
                          title="Matriz de confusão — XGBoost + TF-IDF (teste oficial)")
    save_confusion_heatmap(dados.y_test, pred_teste,
                           pasta_figures / "confusion_heatmap_xgboost_tfidf.png",
                           title="Matriz de confusão 5x5 — XGBoost + TF-IDF (teste oficial)")
    joblib.dump(modelo, pasta_models / "xgboost_tfidf_best.joblib")
    print(f"Teste oficial: acc={metricas['accuracy']:.4f} f1_macro={metricas['f1_macro']:.4f} "
          f"MAE={metricas['mae']:.4f} RMSE={metricas['rmse']:.4f} AUC={metricas['auc']:.4f} "
          f"Acc±1={classificacao['accuracy_adjacent']:.4f}", flush=True)

    # --- SHAP (célula 6): TreeExplainer sobre o melhor modelo ------------------
    saidas = [
        pasta_metrics / "xgboost_tfidf.json",
        pasta_metrics / "xgboost_tfidf_folds.csv",
        pasta_figures / "confusion_matrix_xgboost_tfidf.png",
        pasta_figures / "confusion_heatmap_xgboost_tfidf.png",
        pasta_models / "xgboost_tfidf_best.joblib",
    ]
    if not args.skip_shap:
        import shap

        explainer = shap.TreeExplainer(modelo)
        idx, _ = train_test_split(np.arange(len(dados.y_test)), train_size=args.shap_sample_n,
                                  stratify=dados.y_test, random_state=seed)
        x_shap = dados.x_test[idx]
        valores = explainer.shap_values(x_shap)
        arr = np.asarray(valores)
        if arr.ndim == 3 and arr.shape[-1] == 5:
            por_classe = list(arr.transpose(2, 0, 1))  # formato (n, features, classes) do shap novo
        else:
            por_classe = list(valores)                 # formato lista (uma matriz por classe)
        nomes = np.asarray(
            joblib.load(args.processed_dir / "tfidf_vectorizer.joblib").get_feature_names_out()
        )
        print(f"SHAP: {len(idx)} avaliações × {len(nomes)} termos × {len(por_classe)} classes",
              flush=True)

        _barra_shap(np.vstack(por_classe),
                    f"SHAP global — XGBoost + TF-IDF (amostra de {len(idx)} avaliações)",
                    pasta_figures / "shap_xgboost_tfidf_global_bar.png", nomes)
        for label, valores_classe in enumerate(por_classe):
            _barra_shap(valores_classe,
                        f"SHAP classe {label + 1} estrelas — XGBoost + TF-IDF",
                        pasta_figures / f"shap_xgboost_tfidf_classe_{label + 1}.png", nomes)
        joblib.dump({"feature_names": nomes, "sample_idx": idx,
                     "expected_value": np.asarray(explainer.expected_value),
                     "shap_values": np.stack(por_classe)},
                    pasta_models / "shap_xgboost_tfidf_values.joblib")
        saidas += [pasta_figures / "shap_xgboost_tfidf_global_bar.png"] + [
            pasta_figures / f"shap_xgboost_tfidf_classe_{c}.png" for c in range(1, 6)
        ]
        saidas.append(pasta_models / "shap_xgboost_tfidf_values.joblib")
        print("figuras em results/figures/shap_xgboost_tfidf_*.png | artefato em results/models/",
              flush=True)
    else:
        print("SHAP pulado (--skip-shap)", flush=True)

    print("artefatos:", flush=True)
    for p in saidas:
        print(" ", p, "ok" if p.is_file() else "(AUSENTE!)", flush=True)
    print(f"concluído em {time.perf_counter() - t_artefatos:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
