"""Notebook Colab da Tarefa 18 (Issue 34) — XGBoost + TF-IDF."""

import ast
import json
from pathlib import Path

NOTEBOOK = Path("notebooks/xgboost_tfidf_colab.ipynb")


def _notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _codigo(nb: dict) -> str:
    return "\n".join(
        "".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"
    )


def test_notebook_tem_celulas_obrigatorias():
    src = _codigo(_notebook())
    for token in [
        "files.upload",             # artefatos TF-IDF sobem por upload (não são versionados)
        "run_tfidf_protocol",       # modo rápido usa o protocolo padronizado
        "RandomizedSearchCV",       # sintonia 5-fold no treino
        "compute_fold_metrics",     # métricas por fold -> CSV
        "compute_all_metrics",      # classificação + acurácia adjacente + distâncias
        "save_confusion_matrix",    # matriz de confusão 5x5
        "save_confusion_heatmap",   # heatmap 5x5 (% por recall)
        "ARTICLE_TABLE3",           # comparação com a Tabela 3 do artigo
        "TreeExplainer",            # SHAP com o TreeExplainer
        "get_feature_names_out",    # termos mapeados pelo vetorizador
        "xgboost_tfidf.json",
        "xgboost_tfidf_folds.csv",
        "confusion_matrix_xgboost_tfidf.png",
        "shap_xgboost_tfidf",
        "SEED",
        "N_ITER",
        "RUN_FULL",
    ]:
        assert token in src, f"faltando {token}"


def test_notebook_usa_o_grid_do_repo_sem_redefinir():
    """O grid é a fonte única da verdade no repo; o notebook só o usa."""
    src = _codigo(_notebook())
    assert "from src.models.tfidf_protocol import" in src
    assert "XGB_GRID" in src
    assert "XGB_GRID = {" not in src


def test_celula_de_dependencias_instala_xgboost_e_shap():
    nb = _notebook()
    cell1 = "".join(nb["cells"][1]["source"])
    assert "google.colab" in cell1 and "IN_COLAB" in cell1
    assert "pip install -q xgboost shap" in cell1


def test_celula_1_permite_executar_antes_do_merge():
    """Enquanto a Tarefa 18 não está na main, o Colab troca para a branch do PR (Issue 34)."""
    cell1 = "".join(_notebook()["cells"][1]["source"])
    assert "BRANCH" in cell1
    assert "issue-34-xgboost-tfidf-colab" in cell1
    assert "git checkout" in cell1


def test_celulas_sao_python_valido():
    """Cada célula de código compila (linhas de mágica !/% são ignoradas)."""
    for i, cell in enumerate(_notebook()["cells"]):
        if cell["cell_type"] != "code":
            continue
        linhas = [
            ln for ln in "".join(cell["source"]).splitlines()
            if not ln.lstrip().startswith(("!", "%"))
        ]
        ast.parse("\n".join(linhas), filename=f"<celula-{i}>")


def test_celula_de_configuracao_define_os_padroes_da_issue():
    """Célula 3 executa e expõe SEED, N_ITER, RUN_FULL e a checagem de GPU/CPU."""
    cell3 = "".join(_notebook()["cells"][3]["source"])
    namespace: dict = {}
    exec(compile(cell3, "<celula-3>", "exec"), namespace)
    assert namespace["SEED"] == 42
    assert namespace["N_ITER"] == 10
    assert namespace["RUN_FULL"] in (0, 1)
    assert isinstance(namespace["USE_GPU"], bool)
