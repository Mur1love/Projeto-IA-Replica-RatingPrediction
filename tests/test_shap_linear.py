"""SHAP com LinearExplainer sobre o LinearSVC (Issue 35)."""

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.svm import LinearSVC

from src.evaluation import shap_linear as sl


def _dados(n_por_classe=40, n_cols=30, seed=0):
    rng = np.random.default_rng(seed)
    linhas, ys = [], []
    for y in range(5):
        for _ in range(n_por_classe):
            v = (rng.random(n_cols) < 0.05).astype(float)
            v[y * 6:(y + 1) * 6] += (rng.random(6) < 0.6) * rng.random(6)
            linhas.append(v)
            ys.append(y)
    idx = rng.permutation(len(ys))
    return sp.csr_matrix(np.array(linhas)[idx]), np.array(ys)[idx]


@pytest.fixture(scope="module")
def modelo_e_dados():
    x, y = _dados()
    return LinearSVC(C=1.0, random_state=0, max_iter=5000).fit(x, y), x, y


def test_amostra_estratificada_mantem_proporcao_e_e_reprodutivel():
    y = np.repeat(np.arange(5), 100)
    a = sl.stratified_sample_idx(y, 50, seed=42)
    assert np.array_equal(a, sl.stratified_sample_idx(y, 50, seed=42))
    assert np.bincount(y[a]).tolist() == [10] * 5 and a.tolist() == sorted(a.tolist())
    assert sl.stratified_sample_idx(y, 10_000, seed=42).tolist() == list(range(500))  # n >= len(y)


def test_shap_linear_tem_formato_classes_amostras_termos(modelo_e_dados):
    modelo, x, _ = modelo_e_dados
    valores, esperado = sl.linear_shap_values(modelo, x[:60], x[60:90])
    assert valores.shape == (5, 30, 30) and esperado.shape == (5,)


def test_shap_linear_e_aditivo_e_bate_com_decision_function(modelo_e_dados):
    """sum(SHAP) + valor esperado == decision_function (propriedade de um modelo linear)."""
    modelo, x, _ = modelo_e_dados
    fundo, alvo = x[:100], x[100:140]
    valores, esperado = sl.linear_shap_values(modelo, fundo, alvo)
    reconstruido = valores.sum(axis=2).T + esperado  # (n, classes)
    assert np.allclose(reconstruido, modelo.decision_function(alvo), atol=1e-6)


def test_shap_linear_aceita_matriz_esparsa_sem_densificar_tudo(modelo_e_dados):
    modelo, x, _ = modelo_e_dados
    assert sp.issparse(x)
    valores, _ = sl.linear_shap_values(modelo, x[:50], x[50:60])
    assert np.isfinite(valores).all()


def test_graficos_global_e_por_classe_sao_gerados(tmp_path, modelo_e_dados):
    modelo, x, _ = modelo_e_dados
    valores, _ = sl.linear_shap_values(modelo, x[:50], x[50:80])
    nomes = np.array([f"termo{i}" for i in range(30)])
    caminhos = sl.save_shap_bars(valores, nomes, tmp_path, "shap_svm_tfidf", "SVM + TF-IDF", k=10)
    esperados = {"shap_svm_tfidf_global_bar.png"} | {f"shap_svm_tfidf_classe_{c}.png" for c in range(1, 6)}
    assert {p.name for p in caminhos} == esperados
    assert all(p.is_file() and p.stat().st_size > 0 for p in caminhos)


def test_top_termos_ordena_por_shap_absoluto_medio():
    valores = np.zeros((5, 4, 3))
    valores[:, :, 2] = 3.0   # termo 2 domina
    valores[:, :, 0] = -1.0  # termo 0 vem depois (|.| conta)
    top = sl.top_terms(valores, np.array(["a", "b", "c"]), k=2)
    assert [t for t, _ in top] == ["c", "a"] and top[0][1] == pytest.approx(3.0)


def test_background_inteiro_e_usado_sem_subamostragem_silenciosa(modelo_e_dados):
    """O shap limita o background a 100 linhas por padrão; aqui todas devem entrar."""
    modelo, x, _ = modelo_e_dados
    fundo = x[:150]  # > 100 linhas
    _, esperado = sl.linear_shap_values(modelo, fundo, x[150:160])
    assert np.allclose(esperado, modelo.decision_function(fundo).mean(axis=0), atol=1e-6)
