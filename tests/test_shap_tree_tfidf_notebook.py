"""Notebook de SHAP (Random Forest e Gradient Boosting com TF-IDF): estrutura e saídas pedidas."""

import ast
import json
from pathlib import Path

NOTEBOOK = Path("notebooks/shap_rf_gb_tfidf_colab.ipynb")


def _codigo() -> str:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_notebook_e_json_valido_e_o_codigo_compila():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["cells"]
    ast.parse(_codigo())  # sem '!' nem '%': é Python puro


def test_usa_tree_explainer_e_mapeia_os_termos_pelo_vetorizador():
    src = _codigo()
    for token in ["shap.TreeExplainer", "get_feature_names_out()", "tfidf_vectorizer.joblib",
                  "IN_COLAB", "files.upload", "SMOKE", "SHAP_N_RF", "SHAP_N_GB", "shap_gradient_boosting("]:
        assert token in src, f"faltando {token}"
    assert "LinearExplainer" not in src and "KernelExplainer" not in src


def test_amostra_estratificada_do_teste_e_sem_busca_de_hiperparametros():
    src = _codigo()
    assert "stratify=y" in src and "Xte[idx]" in src
    assert "RandomizedSearchCV" not in src and "GridSearchCV" not in src
    assert "fit(Xte" not in src  # o teste nunca treina o modelo
    assert src.count("modelo.fit(Xtr, ytr)") == 1  # um único reajuste, no treino


def test_gera_as_saidas_pedidas_para_os_dois_modelos():
    src = _codigo()
    for token in ["shap_{nome}_tfidf_global_bar.png", "shap_{nome}_tfidf_classe_{c + 1}.png",
                  "shap_{nome}_tfidf_values.joblib", "shap_{nome}_tfidf.json",
                  '"random_forest"', '"gradient_boosting"', "additivity_max_abs_error"]:
        assert token in src, f"faltando {token}"


def test_melhores_parametros_das_issues_20_e_21():
    modulo = ast.parse(_codigo())
    fallback = next(
        ast.literal_eval(n.value)
        for n in modulo.body
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "PARAMS_FALLBACK" for t in n.targets)
    )
    assert fallback["random_forest"] == {"n_estimators": 300, "max_depth": 40,
                                         "min_samples_split": 10, "max_features": "sqrt"}
    assert fallback["gradient_boosting"] == {"n_estimators": 500, "learning_rate": 0.05, "max_depth": 8,
                                             "subsample": 0.5, "max_features": 0.05}


def test_modo_rapido_grava_fora_de_results_versionado():
    src = _codigo()
    assert '(REPO / "results" / "sample")' in src and 'os.environ.get("SMOKE", "0")' in src
