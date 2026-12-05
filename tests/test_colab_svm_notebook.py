"""Notebook Colab da Tarefa 19 (Issue 35) — SVM (LinearSVC) + TF-IDF."""

import ast
import json
from pathlib import Path

NOTEBOOK = Path("notebooks/svm_tfidf_colab.ipynb")


def _notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _codigo(nb: dict) -> str:
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_notebook_tem_celulas_obrigatorias():
    src = _codigo(_notebook())
    for token in [
        "files.upload",              # artefatos TF-IDF sobem por upload (não são versionados)
        "LinearSVC",                 # modelo da Issue 35 (via LINEAR_SVC_SPEC)
        "LINEAR_SVC_GRID",           # grid de C com L2, fonte única no repo
        "run_tfidf_protocol",        # modo rápido usa o protocolo padronizado
        "RandomizedSearchCV",        # sintonia 5-fold no treino
        "compute_fold_metrics",      # métricas por fold -> CSV
        "compute_all_metrics",       # classificação + Acc±1
        "save_confusion_matrix",     # matriz de confusão 5x5
        "save_confusion_heatmap",
        "baseline_logreg.json",      # comparação com o baseline de Regressão Logística
        "ARTICLE_TABLE3",            # linha SVM da Tabela 3
        "linear_shap_values",        # SHAP com LinearExplainer (via src/)
        "save_shap_bars",
        "get_feature_names_out",     # termos mapeados pelo vetorizador
        "svm_tfidf.json",
        "svm_tfidf_folds.csv",
        "confusion_matrix_svm_tfidf.png",
        "shap_svm_tfidf",
        "SEED", "N_ITER", "RUN_FULL", "SHAP_SAMPLE_N", "SHAP_BACKGROUND_N",
    ]:
        assert token in src, f"faltando {token}"


def test_notebook_usa_o_grid_do_repo_sem_redefinir():
    """O grid é a fonte única da verdade no repo; o notebook só o usa."""
    src = _codigo(_notebook())
    assert "from src.models.tfidf_protocol import" in src
    assert "LINEAR_SVC_GRID = {" not in src


def test_teste_oficial_nao_entra_na_busca():
    src = _codigo(_notebook())
    assert "busca.fit(dados.x_train, dados.y_train)" in src
    assert "fit(dados.x_test" not in src and "fit(Xte" not in src


def test_celula_de_dependencias_instala_shap_sem_pinar_pandas():
    cell1 = "".join(_notebook()["cells"][1]["source"])
    assert "google.colab" in cell1 and "IN_COLAB" in cell1
    assert "pip install -q shap" in cell1
    assert "pandas==" not in cell1 and "numpy==" not in cell1


def test_celula_1_permite_executar_antes_do_merge():
    """Enquanto a Tarefa 19 não está na main, o Colab troca para a branch do PR (Issue 35)."""
    cell1 = "".join(_notebook()["cells"][1]["source"])
    assert "BRANCH" in cell1 and "issue-35-svm-tfidf-colab" in cell1 and "git checkout" in cell1


def test_celulas_sao_python_valido():
    """Cada célula de código compila (linhas de mágica !/% são ignoradas)."""
    for i, cell in enumerate(_notebook()["cells"]):
        if cell["cell_type"] != "code":
            continue
        linhas = [ln for ln in "".join(cell["source"]).splitlines() if not ln.lstrip().startswith(("!", "%"))]
        ast.parse("\n".join(linhas), filename=f"<celula-{i}>")


def test_celula_de_configuracao_define_os_padroes_da_issue():
    """Célula 3 executa e expõe SEED=42, busca exaustiva do grid e limites de RAM do SHAP."""
    cell3 = "".join(_notebook()["cells"][3]["source"])
    ns: dict = {}
    exec(compile(cell3, "<celula-3>", "exec"), ns)
    assert ns["SEED"] == 42
    assert ns["N_ITER"] == len(ns["LINEAR_SVC_GRID"]["C"]) * len(ns["LINEAR_SVC_GRID"]["penalty"])
    assert ns["RUN_FULL"] in (0, 1)
    assert ns["SHAP_SAMPLE_N"] >= ns["SHAP_BACKGROUND_N"] > 0


def test_celulas_1_e_2_funcionam_com_cwd_em_notebooks(monkeypatch):
    """VS Code/Jupyter executam com cwd = notebooks/: a célula 1 deve voltar para a raiz do repo."""
    import os

    raiz = Path(__file__).resolve().parents[1]
    nb = _notebook()
    monkeypatch.chdir(raiz / "notebooks")
    ns: dict = {}
    exec(compile("".join(nb["cells"][1]["source"]), "<celula-1>", "exec"), ns)
    assert Path(os.getcwd()).resolve() == raiz
    assert str(raiz) in __import__("sys").path
    assert (Path("src") / "models" / "tfidf_protocol.py").is_file()
