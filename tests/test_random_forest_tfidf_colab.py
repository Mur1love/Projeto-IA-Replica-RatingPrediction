"""Notebook Random Forest + TF-IDF (Issue 20): estrutura, grid e saídas pedidas."""

import ast
import json
from pathlib import Path

NOTEBOOK = Path("notebooks/random_forest_tfidf_colab.ipynb")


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
        "ensure_tfidf", "compute_all_metrics", "timing",
        "random_forest_tfidf.json", "random_forest_tfidf_folds.csv",
        "confusion_matrix_random_forest_tfidf.png",
    ]:
        assert token in src, f"faltando {token}"


def test_grid_tem_salvaguardas_de_memoria():
    modulo = ast.parse(_codigo())
    grid = next(
        ast.literal_eval(n.value)
        for n in modulo.body
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "PARAM_GRID" for t in n.targets)
    )
    assert grid["max_features"] == ["sqrt"]
    assert None not in grid["max_depth"] and max(grid["max_depth"]) <= 40  # profundidade limitada
    assert {"n_estimators", "max_depth", "min_samples_split"} <= set(grid)


def test_teste_oficial_nao_entra_na_busca():
    src = _codigo()
    assert "search.fit(Xtr, ytr)" in src
    assert "search.fit(Xte" not in src and "fit(Xte" not in src
