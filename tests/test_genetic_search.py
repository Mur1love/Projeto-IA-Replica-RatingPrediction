"""Testes do AG (DEAP) vs. GridSearchCV no LinearSVC + TF-IDF, com dados sintéticos pequenos.

Os testes do AG exigem a biblioteca DEAP (``pip install deap``) e são pulados sem ela;
os demais (espaço de busca, folds, avaliação) rodam sempre.
"""
import json

import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.model_selection import StratifiedKFold, cross_val_score

from scripts import compare_ga_vs_gridsearch_tfidf as cli
from src.evaluation import search_comparison as plots
from src.models import genetic_search as gs
from src.models.tfidf_protocol import LINEAR_SVC_SPEC, TfidfData
from src.preprocessing.embedding import (
    TEST_LABELS_FILE,
    TEST_MATRIX_FILE,
    TRAIN_LABELS_FILE,
    TRAIN_MATRIX_FILE,
)

PEQUENO = gs.GAConfig(pop_size=6, n_generations=3)


def _make(n_per_class, seed, n_cols=60):
    """Matriz esparsa sintética: cada classe ativa um bloco de colunas."""
    rng = np.random.default_rng(seed)
    rows, ys = [], []
    for y in range(5):
        for _ in range(n_per_class):
            v = (rng.random(n_cols) < 0.05).astype(float)
            v[y * 10:(y + 1) * 10] += (rng.random(10) < 0.5) * rng.random(10)
            rows.append(v)
            ys.append(y)
    idx = rng.permutation(len(ys))
    return sp.csr_matrix(np.array(rows)[idx]), np.array(ys)[idx]


@pytest.fixture(scope="module")
def dados():
    x_tr, y_tr = _make(40, 1)
    x_te, y_te = _make(15, 2)
    return TfidfData(x_tr, y_tr, x_te, y_te)


@pytest.fixture
def deap():
    return pytest.importorskip("deap")


# --- espaço de busca ---------------------------------------------------------
def test_grid_tem_56_candidatos_e_esta_dentro_do_espaco():
    assert gs.grid_size() == 56
    genes = {g.name: g for g in gs.SPACE}
    assert set(gs.GRID) == set(genes)
    for nome, valores in gs.GRID.items():
        g = genes[nome]
        for v in valores:
            if g.continuous:
                assert g.low <= v <= g.high
            else:
                assert v in g.options


def test_decode_extremos_e_categoricos():
    baixo = gs.decode([0.0, 0.0, 0.0, 0.0])
    alto = gs.decode([1.0, 1.0, 1.0, 1.0])
    assert baixo == {"C": 0.003, "tol": 1e-4, "loss": "hinge", "class_weight": None}
    assert alto == {"C": 3.0, "tol": 1e-3, "loss": "squared_hinge", "class_weight": "balanced"}
    # genes fora de [0, 1] são limitados, nunca geram valor fora do espaço
    assert gs.decode([-5, 9, -1, 2]) == {**baixo, "tol": 1e-3, "class_weight": "balanced"}


def test_decode_escala_log_e_tamanho():
    meio = gs.decode([0.5, 0.5, 0.49, 0.5])
    assert meio["C"] == pytest.approx(np.sqrt(0.003 * 3.0), rel=1e-3)
    with pytest.raises(ValueError):
        gs.decode([0.1, 0.2])


def test_distribuicoes_aleatorias_cobrem_os_mesmos_hiperparametros():
    dists = gs.random_distributions()
    assert set(dists) == set(gs.GRID)
    amostra = dists["C"].rvs(200, random_state=0)
    assert amostra.min() >= 0.003 and amostra.max() <= 3.0


def test_config_do_ag_valida_argumentos():
    with pytest.raises(ValueError):
        gs.GAConfig(pop_size=1)
    with pytest.raises(ValueError):
        gs.GAConfig(pop_size=4, n_elite=4)
    with pytest.raises(ValueError):
        gs.GAConfig(cxpb=1.5)


# --- folds e avaliação -------------------------------------------------------
def test_folds_sao_os_mesmos_do_protocolo(dados):
    folds = gs.make_folds(dados.y_train, dados.x_train)
    ref = StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(dados.x_train, dados.y_train)
    assert len(folds) == 5
    for (tr, va), (tr2, va2) in zip(folds, ref):
        assert np.array_equal(tr, tr2) and np.array_equal(va, va2)


def test_avaliacao_do_candidato_igual_ao_scorer_f1_macro_do_sklearn(dados):
    folds = gs.make_folds(dados.y_train, dados.x_train)
    params = {"C": 0.3, "tol": 1e-4, "loss": "squared_hinge", "class_weight": "balanced"}
    (media, desvio), = gs.evaluate_candidates([params], dados.x_train, dados.y_train, folds, seed=42, n_jobs=1)
    est = LINEAR_SVC_SPEC.build_estimator(42).set_params(**params)
    ref = cross_val_score(est, dados.x_train, dados.y_train, cv=folds, scoring="f1_macro")
    assert media == pytest.approx(ref.mean(), abs=1e-12)
    assert desvio == pytest.approx(ref.std(), abs=1e-12)
    assert gs.evaluate_candidates([], dados.x_train, dados.y_train, folds, seed=42, n_jobs=1) == []


# --- Algoritmo Genético ------------------------------------------------------
def _avaliador_falso(chamadas):
    """Fitness determinístico e barato: favorece C perto de 0.1, ``hinge`` e class_weight None."""
    def evaluator(candidatos, x, y, folds, *, seed, n_jobs):
        saida = []
        for p in candidatos:
            chamadas.append(gs.params_key(p))
            f = 0.9 - abs(np.log10(p["C"]) + 1) * 0.1 - (p["loss"] != "hinge") * 0.05 - (p["class_weight"] is not None) * 0.02
            saida.append((float(f), 0.001))
        return saida
    return evaluator


def test_ag_nunca_reavalia_o_mesmo_candidato_e_respeita_o_orcamento(deap, dados):
    chamadas = []
    cfg = gs.GAConfig(pop_size=8, n_generations=5)
    folds = gs.make_folds(dados.y_train, dados.x_train)
    r = gs.run_genetic_search(dados.x_train, dados.y_train, folds, cfg, seed=7, n_jobs=1,
                              evaluator=_avaliador_falso(chamadas))
    assert len(chamadas) == len(set(chamadas)) == r["n_model_evaluations"]
    assert r["n_model_evaluations"] <= cfg.pop_size * (cfg.n_generations + 1)
    assert r["n_evaluations_without_cache"] == cfg.pop_size * (cfg.n_generations + 1)
    assert r["n_cv_fits"] == 5 * r["n_model_evaluations"]
    assert len(r["history"]) == cfg.n_generations + 1
    assert [h["generation"] for h in r["history"]] == list(range(cfg.n_generations + 1))
    assert r["history"][-1]["cumulative_evaluations"] == r["n_model_evaluations"]


def test_ag_e_elitista_e_encontra_o_otimo_do_avaliador_falso(deap, dados):
    folds = gs.make_folds(dados.y_train, dados.x_train)
    r = gs.run_genetic_search(dados.x_train, dados.y_train, folds, gs.GAConfig(pop_size=16, n_generations=12),
                              seed=3, n_jobs=1, evaluator=_avaliador_falso([]))
    melhores = [h["best_cv_f1_macro"] for h in r["history"]]
    assert all(b >= a - 1e-12 for a, b in zip(melhores, melhores[1:]))  # elitismo: nunca piora
    assert r["cv_f1_macro"]["mean"] == pytest.approx(max(melhores))
    assert r["best_params"]["loss"] == "hinge" and r["best_params"]["class_weight"] is None
    assert 0.03 <= r["best_params"]["C"] <= 0.3


def test_ag_e_reprodutivel_com_a_mesma_semente_e_difere_com_outra(deap, dados):
    folds = gs.make_folds(dados.y_train, dados.x_train)
    def rodar(seed):
        return gs.run_genetic_search(dados.x_train, dados.y_train, folds, PEQUENO, seed=seed, n_jobs=1,
                                     evaluator=_avaliador_falso([]))
    a, b, c = rodar(5), rodar(5), rodar(6)
    assert [e["params"] for e in a["evaluated"]] == [e["params"] for e in b["evaluated"]]
    assert [e["params"] for e in a["evaluated"]] != [e["params"] for e in c["evaluated"]]


def test_ag_so_devolve_hiperparametros_validos(deap, dados):
    folds = gs.make_folds(dados.y_train, dados.x_train)
    r = gs.run_genetic_search(dados.x_train, dados.y_train, folds, PEQUENO, seed=1, n_jobs=1,
                              evaluator=_avaliador_falso([]))
    for e in r["evaluated"]:
        p = e["params"]
        assert 0.003 <= p["C"] <= 3.0 and 1e-4 <= p["tol"] <= 1e-3
        assert p["loss"] in ("hinge", "squared_hinge") and p["class_weight"] in (None, "balanced")


def test_ag_com_avaliador_real_em_amostra_sintetica(deap, dados):
    folds = gs.make_folds(dados.y_train, dados.x_train)
    r = gs.run_genetic_search(dados.x_train, dados.y_train, folds, PEQUENO, seed=42, n_jobs=1)
    assert 0.0 < r["cv_f1_macro"]["mean"] <= 1.0
    assert r["n_model_evaluations"] >= PEQUENO.pop_size
    assert r["search_seconds"] > 0


# --- comparação completa -----------------------------------------------------
@pytest.fixture(scope="module")
def resultado(dados):
    pytest.importorskip("deap")
    return gs.run_comparison(dados, ga_config=PEQUENO, seed=42, n_jobs=1)


def test_comparacao_roda_os_tres_metodos_no_mesmo_protocolo(resultado):
    m = resultado["methods"]
    assert set(m) == {"grid", "genetic", "random"}
    assert m["grid"]["n_model_evaluations"] == 56
    assert m["grid"]["n_cv_fits"] == 280
    # a busca aleatória recebe exatamente o orçamento (únicas) do AG
    assert m["random"]["n_model_evaluations"] == m["genetic"]["n_model_evaluations"]
    assert resultado["protocol"]["scoring"] == "f1_macro"
    assert "random_state=42" in resultado["protocol"]["cv"]
    for entrada in m.values():
        assert 0.0 <= entrada["cv_f1_macro"]["mean"] <= 1.0
        for k in ("f1_macro", "accuracy", "accuracy_adjacent", "mae", "rmse", "auc"):
            assert k in entrada["test_metrics"]
        t = entrada["timing_seconds"]
        assert t["total_search_and_refit"] >= t["search"] > 0


def test_cv_reportado_do_ag_e_reproduzivel_pelo_mesmo_avaliador(resultado, dados):
    """Reavaliar os melhores hiperparâmetros do AG nos mesmos folds dá exatamente o CV reportado."""
    folds = gs.make_folds(dados.y_train, dados.x_train)
    p = resultado["methods"]["genetic"]["best_params"]
    (media, _), = gs.evaluate_candidates([p], dados.x_train, dados.y_train, folds, seed=42, n_jobs=1)
    assert media == pytest.approx(resultado["methods"]["genetic"]["cv_f1_macro"]["mean"], abs=1e-12)


def test_resultado_e_json_e_o_teste_oficial_so_e_usado_apos_a_busca(resultado):
    json.dumps(resultado, default=gs._json_default)
    assert resultado["data"]["n_test"] == 75
    comp = resultado["comparison"]
    assert comp["evaluation_ratio_genetic_over_grid"] == pytest.approx(
        resultado["methods"]["genetic"]["n_model_evaluations"] / 56
    )


def test_salva_json_csvs_e_figuras(resultado, tmp_path):
    caminhos = gs.save_comparison(resultado, tmp_path)
    caminhos.update(plots.save_search_figures(resultado, tmp_path))
    for caminho in caminhos.values():
        assert caminho.is_file() and caminho.stat().st_size > 0
    linhas = caminhos["csv"].read_text(encoding="utf-8").strip().splitlines()
    assert len(linhas) == 1 + 3
    assert caminhos["history"].read_text(encoding="utf-8").count("\n") == PEQUENO.n_generations + 2
    assert json.loads(caminhos["json"].read_text(encoding="utf-8"))["task"] == "ga_vs_gridsearch_tfidf"


def test_csv_inclui_linha_da_referencia_da_tarefa_16(resultado, tmp_path):
    ref = {"n_model_evaluations": 7, "best_params": {"C": 0.1}, "cv_f1_macro": {"mean": 0.48, "std": 0.002},
           "test_metrics": {"f1_macro": 0.476, "accuracy": 0.487, "accuracy_adjacent": 0.859},
           "timing_seconds": {"search_and_refit": 155.6}}
    caminhos = gs.save_comparison({**resultado, "reference_task16": ref}, tmp_path)
    linhas = caminhos["csv"].read_text(encoding="utf-8").strip().splitlines()
    assert len(linhas) == 1 + 3 + 1 and "TAREFA 16" in linhas[-1] and "155.6" in linhas[-1]


def test_referencia_da_tarefa_16(tmp_path):
    assert gs.load_task16_reference(None) is None
    assert gs.load_task16_reference(tmp_path / "nao_existe.json") is None
    ref = tmp_path / "svm_tfidf.json"
    ref.write_text(json.dumps({
        "protocol": {"search": "RandomizedSearchCV", "n_candidates_evaluated": 7},
        "best_params": {"C": 0.1}, "cv_f1_macro": {"mean": 0.48, "std": 0.002},
        "test_metrics": {"f1_macro": 0.476, "accuracy": 0.487, "mae": 0.7, "rmse": 1.1, "auc": 0.83},
        "classification": {"accuracy_adjacent": 0.859},
    }), encoding="utf-8")
    r = gs.load_task16_reference(ref)
    assert r["n_model_evaluations"] == 7 and r["test_metrics"]["accuracy_adjacent"] == 0.859


def test_erro_claro_quando_uma_classe_tem_menos_exemplos_que_folds(dados):
    y = dados.y_train.copy()
    y[np.flatnonzero(y == 4)[3:]] = 3  # classe 4 fica com 3 exemplos (< 5 folds)
    with pytest.raises(ValueError, match="folds"):
        gs.run_comparison(TfidfData(dados.x_train, y, dados.x_test, dados.y_test), ga_config=PEQUENO)


# --- CLI ---------------------------------------------------------------------
def test_cli_modo_rapido_grava_em_results_sample(deap, tmp_path, dados):
    proc = tmp_path / "processed"
    proc.mkdir()
    sp.save_npz(proc / TRAIN_MATRIX_FILE, dados.x_train)
    sp.save_npz(proc / TEST_MATRIX_FILE, dados.x_test)
    np.save(proc / TRAIN_LABELS_FILE, dados.y_train)
    np.save(proc / TEST_LABELS_FILE, dados.y_test)
    saida = tmp_path / "saida"
    rc = cli.main(["--processed-dir", str(proc), "--output-dir", str(saida), "--sample-n", "100",
                   "--n-jobs", "1", "--pop-size", "4", "--generations", "1",
                   "--reference-json", str(tmp_path / "nao_existe.json")])
    assert rc == 0
    assert (saida / "metrics" / "ga_vs_gridsearch_tfidf.json").is_file()
    assert (saida / "figures" / "ga_convergence_tfidf.png").is_file()
    d = json.loads((saida / "metrics" / "ga_vs_gridsearch_tfidf.json").read_text(encoding="utf-8"))
    assert d["data"]["sample_n"] == 100


def test_cli_sem_artefatos_tfidf_da_erro_claro(tmp_path):
    with pytest.raises(SystemExit):
        cli.main(["--processed-dir", str(tmp_path), "--output-dir", str(tmp_path / "o")])
