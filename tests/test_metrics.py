"""Métricas do baseline (Issue 7), classificação, tolerância ordinal e distâncias."""

import numpy as np
import pytest

from src.evaluation.metrics import (
    compute_adjacent_accuracy,
    compute_all_metrics,
    compute_binary_auc,
    compute_classification_metrics,
    compute_distance_metrics,
    compute_metrics,
    majority_class_label,
    predict_majority,
)
from src.evaluation.plots import recall_normalized, save_confusion_heatmap


def test_compute_metrics_valores_conhecidos():
    y_true = np.array([0, 1, 2, 3, 4, 4])
    y_pred = np.array([0, 1, 2, 3, 3, 4])
    m = compute_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(5 / 6)
    assert 0.0 <= m["f1_macro"] <= 1.0
    assert m["mae"] == pytest.approx(1 / 6)  # erro de 1 estrela em 1 de 6
    assert m["rmse"] == pytest.approx((1 / 6) ** 0.5)


def test_majority_class_label_e_predict():
    assert majority_class_label(np.array([0, 4, 4, 1, 4])) == 4
    np.testing.assert_array_equal(
        predict_majority(np.array([0, 1, 1]), 3), np.array([1, 1, 1])
    )


# --- Limites teóricos das métricas novas (classificação, tolerância ordinal, distâncias) ---
RNG = np.random.default_rng(0)
Y_TRUE = RNG.integers(0, 5, 500)
Y_PRED = RNG.integers(0, 5, 500)
ESCALARES = ("accuracy", "f1_macro", "f1_weighted", "precision_macro", "recall_macro")


@pytest.mark.parametrize("pred", [Y_PRED, Y_TRUE, (Y_TRUE + 1) % 5, np.zeros(500, int)])
def test_metricas_de_classificacao_ficam_em_0_1(pred):
    m = compute_classification_metrics(Y_TRUE, pred)
    for k in ESCALARES:
        assert 0.0 <= m[k] <= 1.0, k
    for c in m["per_class"].values():
        assert 0.0 <= c["precision"] <= 1.0 and 0.0 <= c["recall"] <= 1.0 and 0.0 <= c["f1"] <= 1.0


def test_predicao_perfeita_vale_1():
    m = compute_classification_metrics(Y_TRUE, Y_TRUE)
    assert all(m[k] == pytest.approx(1.0) for k in ESCALARES)
    assert compute_adjacent_accuracy(Y_TRUE, Y_TRUE) == 1.0


def test_tudo_errado_vale_0():
    pred = (Y_TRUE + 1) % 5
    m = compute_classification_metrics(Y_TRUE, pred)
    assert m["accuracy"] == 0.0 and m["f1_macro"] == 0.0 and m["recall_macro"] == 0.0


def test_relatorio_por_classe_tem_estrelas_1_a_5_e_suporte_soma_n():
    m = compute_classification_metrics(Y_TRUE, Y_PRED)
    assert list(m["per_class"]) == [1, 2, 3, 4, 5]
    assert sum(c["support"] for c in m["per_class"].values()) == len(Y_TRUE)


def test_valores_conhecidos():
    y_true = [0, 0, 1, 1, 2, 3, 4, 4]
    y_pred = [0, 1, 1, 1, 2, 3, 4, 3]
    m = compute_classification_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["per_class"][1]["recall"] == pytest.approx(0.5)
    assert m["per_class"][2]["precision"] == pytest.approx(2 / 3)
    assert m["recall_macro"] == pytest.approx(np.mean([0.5, 1, 1, 1, 0.5]))


def test_f1_ponderado_e_media_dos_f1_por_suporte():
    m = compute_classification_metrics(Y_TRUE, Y_PRED)
    pc = m["per_class"].values()
    esperado = sum(c["f1"] * c["support"] for c in pc) / len(Y_TRUE)
    assert m["f1_weighted"] == pytest.approx(esperado)
    assert m["f1_macro"] == pytest.approx(np.mean([c["f1"] for c in pc]))


def test_classe_ausente_nao_gera_nan():
    m = compute_classification_metrics([0, 0, 1], [0, 0, 1])  # estrelas 3-5 sem exemplos
    assert m["per_class"][5] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    assert not np.isnan(m["f1_macro"])


def test_acuracia_adjacente_limites_e_monotonia():
    a0 = compute_adjacent_accuracy(Y_TRUE, Y_PRED, tolerance=0)
    a1 = compute_adjacent_accuracy(Y_TRUE, Y_PRED)
    a2 = compute_adjacent_accuracy(Y_TRUE, Y_PRED, tolerance=2)
    assert a0 == pytest.approx(compute_classification_metrics(Y_TRUE, Y_PRED)["accuracy"])
    assert 0.0 <= a0 <= a1 <= a2 <= 1.0
    assert compute_adjacent_accuracy(Y_TRUE, Y_PRED, tolerance=4) == 1.0


def test_acuracia_adjacente_valor_conhecido():
    # diferenças absolutas: 0, 1, 2, 4 -> 2 de 4 dentro de ±1
    assert compute_adjacent_accuracy([0, 0, 0, 0], [0, 1, 2, 4]) == 0.5


@pytest.mark.parametrize("tol", [-1, 1.5])
def test_tolerancia_invalida(tol):
    with pytest.raises(ValueError):
        compute_adjacent_accuracy([0, 1], [0, 1], tolerance=tol)


def test_distancias_valores_conhecidos():
    d = compute_distance_metrics([0, 0, 0, 0], [0, 1, 2, 4])  # erros 0,1,2,4
    assert d["manhattan"] == 7.0
    assert d["euclidean"] == pytest.approx(np.sqrt(21))


def test_distancias_limites_teoricos():
    d = compute_distance_metrics(Y_TRUE, Y_PRED)
    m = compute_metrics(Y_TRUE, Y_PRED)
    n = len(Y_TRUE)
    assert d["manhattan"] >= 0 and d["euclidean"] >= 0
    assert d["euclidean"] <= d["manhattan"] + 1e-9          # ||x||2 <= ||x||1
    assert d["manhattan"] / n == pytest.approx(m["mae"])      # L1 / n = MAE
    assert d["euclidean"] / np.sqrt(n) == pytest.approx(m["rmse"])  # L2 / sqrt(n) = RMSE
    assert 0.0 <= d["manhattan_norm"] <= 1.0 and 0.0 <= d["euclidean_norm"] <= 1.0


def test_distancias_zero_se_perfeito_e_1_no_pior_caso():
    z = compute_distance_metrics(Y_TRUE, Y_TRUE)
    assert z["manhattan"] == 0 and z["euclidean"] == 0
    pior = compute_distance_metrics([0, 4, 0, 4], [4, 0, 4, 0])
    assert pior["manhattan_norm"] == pytest.approx(1.0)
    assert pior["euclidean_norm"] == pytest.approx(1.0)


def test_distancias_sao_simetricas():
    a, b = compute_distance_metrics(Y_TRUE, Y_PRED), compute_distance_metrics(Y_PRED, Y_TRUE)
    assert a == pytest.approx(b)


def test_auc_binarizada_limites():
    assert compute_binary_auc(Y_TRUE, Y_TRUE) == 1.0
    assert 0.0 <= compute_binary_auc(Y_TRUE, Y_PRED) <= 1.0
    assert np.isnan(compute_binary_auc([0, 1, 2], [0, 1, 2]))  # só classe negativa


def test_compute_all_metrics_reune_tudo():
    m = compute_all_metrics(Y_TRUE, Y_PRED)
    for k in ("mae", "rmse", "auc", "accuracy_adjacent", "manhattan", "euclidean",
              "f1_weighted", "per_class"):
        assert k in m
    assert m["accuracy_adjacent"] >= m["accuracy"]


@pytest.mark.parametrize("func", [compute_classification_metrics, compute_adjacent_accuracy,
                                  compute_distance_metrics])
def test_entradas_invalidas(func):
    with pytest.raises(ValueError):
        func([0, 1], [0])           # tamanhos diferentes
    with pytest.raises(ValueError):
        func([0, 5], [0, 1])        # label fora de 0..4
    with pytest.raises(ValueError):
        func([], [])                # vazio


def test_recall_normalizado_soma_100_por_linha():
    cm = np.array([[2, 2, 0, 0, 0], [0, 0, 0, 0, 0], [1, 0, 3, 0, 0],
                   [0, 0, 0, 4, 0], [0, 0, 0, 1, 1]])
    pct = recall_normalized(cm)
    assert pct[0, 0] == 50.0 and pct[1].sum() == 0.0  # linha vazia não vira NaN
    assert np.allclose(pct.sum(axis=1)[[0, 2, 3, 4]], 100.0)
    assert not np.isnan(pct).any()


def test_heatmap_gera_png(tmp_path):
    p = save_confusion_heatmap(Y_TRUE, Y_PRED, tmp_path / "sub" / "cm.png")
    assert p.is_file() and p.stat().st_size > 0
