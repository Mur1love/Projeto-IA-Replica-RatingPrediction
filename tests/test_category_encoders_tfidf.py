import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from src.models.category_encoders_tfidf import (
    _fit_encode, evaluate_encoder, load_aligned_categories,
)


def test_categorias_alinhadas_com_descarte_identico_ao_tfidf(tmp_path):
    from scipy.sparse import save_npz, csr_matrix
    train = pd.DataFrame({"categoria": ["auto", "baby", "games", "pets"],
                          "text": ["texto valido", "   ", "outro texto", None]})
    test = pd.DataFrame({"categoria": ["food", "toys", "moda"],
                         "text": ["texto teste", "", "mais texto"]})
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    save_npz(tmp_path / "tfidf_train.npz", csr_matrix((2, 3)))
    save_npz(tmp_path / "tfidf_test.npz", csr_matrix((2, 3)))
    tr, te = load_aligned_categories(tmp_path / "train.csv", tmp_path / "test.csv", tmp_path)
    assert tr.tolist() == ["auto", "games"]
    assert te.tolist() == ["food", "moda"]


def test_categorias_rejeitam_desalinhamento(tmp_path):
    from scipy.sparse import save_npz, csr_matrix
    pd.DataFrame({"categoria": ["auto", "baby"], "text": ["texto", "outro"]}).to_csv(
        tmp_path / "train.csv", index=False)
    pd.DataFrame({"categoria": ["food"], "text": ["texto"]}).to_csv(
        tmp_path / "test.csv", index=False)
    save_npz(tmp_path / "tfidf_train.npz", csr_matrix((1, 2)))
    save_npz(tmp_path / "tfidf_test.npz", csr_matrix((1, 2)))
    with pytest.raises(ValueError, match="desalinhamento"):
        load_aligned_categories(tmp_path / "train.csv", tmp_path / "test.csv", tmp_path)


def test_target_encoder_ajustado_somente_com_fold_de_treino(monkeypatch):
    import src.models.category_encoders_tfidf as mod
    calls = {"fit_y": None, "transform_categories": None}

    class SpyTargetEncoder:
        def __init__(self, **kwargs):
            pass
        def fit_transform(self, x, y):
            calls["fit_y"] = np.asarray(y).copy()
            return np.zeros((len(x), 2))
        def transform(self, x):
            calls["transform_categories"] = np.asarray(x).ravel().tolist()
            return np.zeros((len(x), 2))

    monkeypatch.setattr(mod, "TargetEncoder", SpyTargetEncoder)
    y_fold = np.array([0, 1, 2, 3])
    z_train, z_valid = _fit_encode("target", np.array(["a", "b", "a", "b"]),
                                   y_fold, np.array(["c", "d"]))
    np.testing.assert_array_equal(calls["fit_y"], y_fold)
    assert calls["transform_categories"] == ["c", "d"]
    assert z_train.shape == (4, 2) and z_valid.shape == (2, 2)


def test_target_encoder_produz_matriz_esparsa_sem_vazar_validacao():
    cats = np.array(["a", "b", "a", "b", "c"] * 10)
    y = np.tile(np.array([0, 1, 2, 3, 4]), 10)
    ztr, zva = _fit_encode("target", cats, y, np.array(["categoria_nova", "a"]))
    assert sp.issparse(ztr) and sp.issparse(zva)
    assert ztr.shape[0] == len(y) and zva.shape[0] == 2


def test_target_encoder_e_deterministico_com_a_semente():
    cats = np.array(["a", "b", "c"] * 30)
    y = np.tile(np.arange(5), 18)
    z1, _ = _fit_encode("target", cats, y, seed=42)
    z2, _ = _fit_encode("target", cats, y, seed=42)
    np.testing.assert_array_equal(z1.toarray(), z2.toarray())


def test_ordinal_encoder_padroniza_apenas_com_dados_de_treino():
    ztr, zva = _fit_encode("ordinal", np.array(["a", "b", "c", "a"]),
                           np.array([0, 1, 2, 0]), np.array(["c", "nova"]))
    assert sp.issparse(ztr) and sp.issparse(zva)
    assert np.isfinite(ztr.data).all() and np.isfinite(zva.data).all()
    # OrdinalEncoder ordena alfabeticamente (a=0, b=1, c=2) e "nova" vira -1.
    # O esperado usa mean/std APENAS dos códigos de treino (StandardScaler, ddof=0);
    # um scaler ajustado também com a validação mudaria esses valores.
    codigos_treino = np.array([0.0, 1.0, 2.0, 0.0])
    esperado = (np.array([2.0, -1.0]) - codigos_treino.mean()) / codigos_treino.std(ddof=0)
    np.testing.assert_allclose(zva.data, esperado)


def test_avaliacao_encoder_com_dados_sinteticos():
    xtr = sp.random(100, 12, density=.25, random_state=42, format="csr")
    xte = sp.random(30, 12, density=.25, random_state=43, format="csr")
    ytr = np.tile(np.arange(5), 20)
    yte = np.tile(np.arange(5), 6)
    c_tr = np.array(["a", "b"] * 50)
    c_te = np.array(["a", "b"] * 15)
    result = evaluate_encoder("onehot", xtr, ytr, c_tr, xte, yte, c_te)
    assert set(result["test_metrics"]) == {"accuracy", "f1_macro", "f1_weighted", "Acc±1"}
    assert result["protocol"]["scoring"] == "f1_macro"
