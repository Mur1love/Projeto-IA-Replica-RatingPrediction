import json
 
import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
 
from src.models import tfidf_protocol as tp
from src.preprocessing.embedding import (
    TEST_LABELS_FILE,
    TEST_MATRIX_FILE,
    TRAIN_LABELS_FILE,
    TRAIN_MATRIX_FILE,
)
from scripts import train_tfidf_model as cli
 
 
def _make(n_per_class, seed, n_cols=40):
    """Matriz esparsa sintética: cada classe ativa um bloco de colunas."""
    rng = np.random.default_rng(seed)
    rows, ys = [], []
    for y in range(5):
        for _ in range(n_per_class):
            v = (rng.random(n_cols) < 0.05).astype(float)
            v[y * 8:(y + 1) * 8] += (rng.random(8) < 0.6) * rng.random(8)
            rows.append(v)
            ys.append(y)
    idx = rng.permutation(len(ys))
    return sp.csr_matrix(np.array(rows)[idx]), np.array(ys)[idx]
 
 
@pytest.fixture
def processed(tmp_path):
    x_tr, y_tr = _make(40, 1)
    x_te, y_te = _make(12, 2)
    sp.save_npz(tmp_path / TRAIN_MATRIX_FILE, x_tr)
    sp.save_npz(tmp_path / TEST_MATRIX_FILE, x_te)
    np.save(tmp_path / TRAIN_LABELS_FILE, y_tr)
    np.save(tmp_path / TEST_LABELS_FILE, y_te)
    return tmp_path
 
 
def test_carrega_matrizes_e_rotulos(processed):
    data = tp.load_tfidf_data(processed)
    assert sp.issparse(data.x_train) and data.x_train.shape == (200, 40)
    assert data.x_test.shape == (60, 40)
    assert sorted(set(data.y_train)) == [0, 1, 2, 3, 4]
 
 
def test_artefato_ausente_da_erro_claro(tmp_path):
    with pytest.raises(FileNotFoundError, match="TF-IDF"):
        tp.load_tfidf_data(tmp_path)
 
 
def test_linhas_e_rotulos_inconsistentes_interrompem(processed):
    np.save(processed / TRAIN_LABELS_FILE, np.zeros(10, dtype=int))
    with pytest.raises(ValueError, match="linhas"):
        tp.load_tfidf_data(processed)
 
 
def test_cv_e_stratified_kfold_5_shuffle_seed_42():
    cv = tp.build_cv()
    assert isinstance(cv, StratifiedKFold)
    assert (cv.n_splits, cv.shuffle, cv.random_state) == (5, True, 42)
 
 
def test_cv_estratifica_pelo_rating():
    _, y = _make(40, 1)
    for _, te in tp.build_cv().split(np.zeros(len(y)), y):
        assert np.bincount(y[te], minlength=5).tolist() == [8] * 5
 
 
def test_modelos_expostos():
    assert set(tp.MODELS) == {"xgboost", "svm", "random_forest", "gradient_boosting"}
    assert tp.SCORING == "f1_macro"
 
 
@pytest.mark.parametrize("nome", ["svm", "random_forest", "gradient_boosting"])
def test_protocolo_completo_por_modelo(processed, nome):
    data = tp.load_tfidf_data(processed)
    r = tp.run_tfidf_protocol(tp.MODELS[nome], data, n_iter=2, n_jobs=1)
    assert r["protocol"]["scoring"] == "f1_macro"
    assert "n_splits=5, shuffle=True, random_state=42" in r["protocol"]["cv"]
    assert r["protocol"]["n_candidates_evaluated"] == 2
    assert r["data"]["n_train"] == 200 and r["data"]["n_test"] == 60  # teste oficial inteiro
    assert set(r["best_params"]) <= set(tp.MODELS[nome].param_distributions)
    m = r["test_metrics"]
    assert m["f1_macro"] > 0.4  # o sinal sintético é aprendível
    assert {"mae", "rmse", "accuracy", "auc"} <= set(m)
 
 
def test_grid_xgboost_cobre_regularizacao_e_tree_method():
    """Issue 34: grid do XGBoost p/ texto esparso pede reg_alpha, reg_lambda e tree_method."""
    assert set(tp.XGB_GRID) == {
        "n_estimators", "learning_rate", "max_depth", "subsample", "colsample_bytree",
        "reg_alpha", "reg_lambda", "tree_method",
    }
    assert tp.XGB_GRID["tree_method"] == ["hist"]


def test_xgboost_roda_se_instalado(processed):
    pytest.importorskip("xgboost")
    data = tp.load_tfidf_data(processed)
    r = tp.run_tfidf_protocol(tp.MODELS["xgboost"], data, n_iter=2, n_jobs=1)
    assert r["model"] == "xgboost" and r["test_metrics"]["f1_macro"] > 0.4
 
 
def test_refit_no_treino_completo_e_teste_fora_da_busca(processed, monkeypatch):
    """A busca só vê o treino; o refit é automático (refit=True)."""
    vistos = {}
    original = RandomizedSearchCV.fit
 
    def espiao(self, X, y=None, **kw):
        vistos.update(n=X.shape[0], refit=self.refit, scoring=self.scoring)
        return original(self, X, y, **kw)
 
    monkeypatch.setattr(RandomizedSearchCV, "fit", espiao)
    data = tp.load_tfidf_data(processed)
    tp.run_tfidf_protocol(tp.MODELS["svm"], data, n_iter=1)
    assert vistos == {"n": 200, "refit": True, "scoring": "f1_macro"}
 
 
def test_reprodutivel_com_a_mesma_seed(processed):
    data = tp.load_tfidf_data(processed)
    a = tp.run_tfidf_protocol(tp.MODELS["random_forest"], data, n_iter=2, seed=7)
    b = tp.run_tfidf_protocol(tp.MODELS["random_forest"], data, n_iter=2, seed=7)
    assert a["best_params"] == b["best_params"] and a["test_metrics"] == b["test_metrics"]
 
 
def test_classe_com_poucos_exemplos_interrompe(processed):
    data = tp.load_tfidf_data(processed)
    data.y_train[:] = 0
    data.y_train[:3] = 1
    with pytest.raises(ValueError, match="n_splits"):
        tp.run_tfidf_protocol(tp.MODELS["svm"], data, n_iter=1)
 
 
def test_subsample_estratifica_e_valida_minimo(processed):
    data = tp.load_tfidf_data(processed)
    sub = tp.subsample(data, 100)
    assert sub.x_train.shape[0] == 100 and sub.sample_n == 100
    assert np.bincount(sub.y_train).tolist() == [20] * 5
    with pytest.raises(ValueError, match=">="):
        tp.subsample(data, 10)
 
 
def test_save_result_grava_json(processed, tmp_path):
    data = tp.load_tfidf_data(processed)
    r = tp.run_tfidf_protocol(tp.MODELS["svm"], data, n_iter=1)
    path = tp.save_result(r, tmp_path / "out")
    assert path.name == "svm_tfidf_cv.json"
    assert json.loads(path.read_text(encoding="utf-8"))["model"] == "svm"
 
 
def test_cli_ponta_a_ponta(processed, tmp_path, capsys):
    out = tmp_path / "saida"
    rc = cli.main(["--model", "svm", "--n-iter", "1", "--n-jobs", "1", "--seed", "3",
                   "--processed-dir", str(processed), "--output-dir", str(out),
                   "--train", str(tmp_path / "nao.csv"), "--test", str(tmp_path / "nao.csv")])
    assert rc == 0
    payload = json.loads((out / "metrics" / "svm_tfidf_cv.json").read_text(encoding="utf-8"))
    assert payload["protocol"]["seed"] == 3
 
 
def test_cli_rejeita_modelo_invalido(processed):
    with pytest.raises(SystemExit):
        cli.main(["--model", "lstm", "--processed-dir", str(processed)])
 
 
def test_cli_sem_artefatos_falha_com_mensagem(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["--model", "svm", "--processed-dir", str(tmp_path / "vazio"),
                  "--train", str(tmp_path / "x.csv"), "--test", str(tmp_path / "y.csv")])
 


def test_grid_linear_svc_busca_c_com_regularizacao_l2():
    """Issue 35: LinearSVC sintoniza C (escala logarítmica) com penalidade L2 fixa."""
    assert set(tp.LINEAR_SVC_GRID) == {"C", "penalty"}
    assert tp.LINEAR_SVC_GRID["penalty"] == ["l2"]
    c = tp.LINEAR_SVC_GRID["C"]
    assert len(c) >= 5 and c == sorted(c) and min(c) < 0.1 < max(c)


def test_spec_linear_svc_usa_linearsvc_reprodutivel():
    from sklearn.svm import LinearSVC

    est = tp.LINEAR_SVC_SPEC.build_estimator(7)
    assert isinstance(est, LinearSVC)
    assert est.random_state == 7 and est.max_iter >= 5000  # evita ConvergenceWarning em texto esparso
    assert tp.LINEAR_SVC_SPEC.param_distributions is tp.LINEAR_SVC_GRID
    assert "linear_svc" not in tp.MODELS  # o "svm" (SVC) das tarefas anteriores segue intacto


def test_protocolo_completo_com_linear_svc(processed):
    data = tp.load_tfidf_data(processed)
    n_iter = len(tp.LINEAR_SVC_GRID["C"])  # grid pequeno: busca exaustiva
    r = tp.run_tfidf_protocol(tp.LINEAR_SVC_SPEC, data, n_iter=n_iter, n_jobs=1)
    assert r["model"] == "linear_svc"
    assert r["protocol"]["n_candidates_evaluated"] == n_iter
    assert r["best_params"]["penalty"] == "l2"
    assert r["test_metrics"]["f1_macro"] > 0.4
    assert r["test_metrics"]["auc_scores"] > 0.5  # decision_function alimenta o AUC por scores
