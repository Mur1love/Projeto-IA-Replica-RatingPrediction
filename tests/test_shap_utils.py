"""Utilitários de SHAP (numpy/matplotlib, sem o pacote shap)."""

import numpy as np
import pytest

from src.evaluation.shap_utils import (
    additivity_error,
    mean_abs_importance,
    normalize_shap_values,
    save_shap_bar,
    shap_gradient_boosting,
    top_terms,
)

N, F, C = 7, 11, 5


def _valores(seed=0):
    return np.random.default_rng(seed).normal(size=(C, N, F))


def test_normaliza_array_3d_do_shap_novo():
    base = _valores()
    novo = base.transpose(1, 2, 0)  # (n, features, classes)
    assert np.array_equal(normalize_shap_values(novo), base)


def test_normaliza_lista_por_classe_do_shap_antigo():
    base = _valores()
    assert np.array_equal(normalize_shap_values([base[c] for c in range(C)]), base)


def test_normaliza_rejeita_formatos_invalidos():
    with pytest.raises(ValueError):
        normalize_shap_values(np.zeros((N, F)))
    with pytest.raises(ValueError):
        normalize_shap_values(np.zeros((N, F, 3)))
    with pytest.raises(ValueError):
        normalize_shap_values([np.zeros((N, F))] * 3)


def test_top_terms_ordena_pelo_shap_medio_absoluto():
    v = np.zeros((4, 3))
    v[:, 0], v[:, 1], v[:, 2] = 0.1, -0.9, 0.5  # |SHAP| médio: 0.1, 0.9, 0.5
    termos = top_terms(v, np.array(["a", "b", "c"]), k=2)
    assert [t["term"] for t in termos] == ["b", "c"]
    assert termos[0]["mean_abs_shap"] == pytest.approx(0.9)
    assert np.allclose(mean_abs_importance(v), [0.1, 0.9, 0.5])


def test_aditividade_zero_quando_a_soma_reproduz_a_saida():
    por_classe = _valores()
    esperado = np.linspace(0.1, 0.5, C)
    saida = por_classe.sum(axis=2).T + esperado[None, :]
    assert additivity_error(por_classe, esperado, saida) == pytest.approx(0.0, abs=1e-12)
    assert additivity_error(por_classe, esperado, saida + 0.25) == pytest.approx(0.25)


def test_save_shap_bar_grava_png(tmp_path):
    destino = tmp_path / "figs" / "barra.png"
    nomes = np.array([f"termo{i}" for i in range(F)])
    caminho = save_shap_bar(_valores()[0], nomes, "teste", destino, k=5)
    assert caminho == destino and destino.stat().st_size > 1000


class _ExplicadorFalso:
    """Imita shap.TreeExplainer(DecisionTreeRegressor): valores que somam à predição da árvore."""

    def __init__(self, arvore):
        self.arvore = arvore
        self.expected_value = float(arvore.tree_.value[0].ravel()[0])  # predição na raiz

    def shap_values(self, X, check_additivity=True):
        v = np.zeros(X.shape)
        v[:, 0] = self.arvore.predict(X) - self.expected_value
        return v


def test_shap_gradient_boosting_soma_arvores_e_reproduz_decision_function():
    from sklearn.ensemble import GradientBoostingClassifier

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 6))
    y = rng.integers(0, 5, size=120)
    modelo = GradientBoostingClassifier(n_estimators=8, max_depth=2, learning_rate=0.3, random_state=0).fit(X, y)
    por_classe, esperado = shap_gradient_boosting(modelo, X[:20], _ExplicadorFalso)
    assert por_classe.shape == (5, 20, 6) and esperado.shape == (5,)
    assert additivity_error(por_classe, esperado, modelo.decision_function(X[:20])) < 1e-9
