"""Notebook Gradient Boosting + TF-IDF: estrutura, grid e saídas pedidas na issue."""

import ast
import json
from pathlib import Path

NOTEBOOK = Path("notebooks/gradient_boosting_tfidf_colab.ipynb")


def _codigo() -> str:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_notebook_e_json_valido_e_o_codigo_compila():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["cells"]
    ast.parse(_codigo())  # sem '!' nem '%': é Python puro


def test_notebook_tem_o_protocolo_e_as_saidas_pedidas():
    src = _codigo()
    for token in [
        "google.colab", "IN_COLAB", "files.upload",
        "StratifiedKFold", "N_SPLITS = 5", "RandomizedSearchCV", "refit=True",
        "GradientBoostingClassifier(random_state=SEED)",
        "ensure_tfidf", "compute_all_metrics", "timing", "peak_rss_mb",
        "gradient_boosting_tfidf.json", "gradient_boosting_tfidf_folds.csv",
        "confusion_matrix_gradient_boosting_tfidf.png",
    ]:
        assert token in src, f"faltando {token}"


def _grid() -> dict:
    modulo = ast.parse(_codigo())
    return next(
        ast.literal_eval(n.value)
        for n in modulo.body
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "PARAM_GRID" for t in n.targets)
    )


def test_grid_cobre_os_parametros_da_issue_com_restricoes():
    grid = _grid()
    assert {"n_estimators", "learning_rate", "max_depth", "subsample", "max_features"} <= set(grid)
    assert None not in grid["max_depth"] and max(grid["max_depth"]) <= 10   # profundidade limitada
    assert max(grid["subsample"]) < 1.0                                     # boosting estocástico
    assert grid["max_features"] == [0.05]                                   # nunca todas as 28,5 mil colunas


def test_teste_oficial_nao_entra_na_busca():
    src = _codigo()
    assert "search.fit(Xtr, ytr)" in src
    assert "search.fit(Xte" not in src and "fit(Xte" not in src


def test_json_compara_com_a_tabela3_do_artigo_no_formato_do_xgboost():
    src = _codigo()
    for token in ["add_article_comparison(payload)", "comparison_with_article_table3",
                  "cv_f1_macro", "test_metrics", "versions", "computational"]:
        assert token in src, f"faltando {token}"
    # Tabela 3 do artigo, linha Gradient Boosting (MAE, RMSE, AUC)
    assert '"mae": (0.9612, 0.0061)' in src and '"rmse": (1.3727, 0.0051)' in src
    assert '"auc": (0.7318, 0.0058)' in src


def test_grid_comporta_os_100_candidatos_autorizados():
    import math
    grid = _grid()
    assert math.prod(len(v) for v in grid.values()) >= 100        # senão n_iter=100 seria cortado
    assert 'os.environ.get("N_ITER", "100")' in _codigo()
    assert '"n_iter_requested": N_ITER' in _codigo()


def test_notebook_salva_o_modelo_para_reuso():
    src = _codigo()
    assert "joblib.dump(best, model_path" in src
    assert "gradient_boosting_tfidf_best.joblib" in src
    assert "search.fit(Xte" not in src          # salvar o modelo não mexe no protocolo
