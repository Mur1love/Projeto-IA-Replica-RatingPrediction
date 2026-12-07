"""Verificação do Acc±1 da LR do baseline (Issue 38)."""

import json
from pathlib import Path

import pytest

from scripts.verify_baseline_acc_adjacent import (
    carregar_config_baseline,
    validar_transcricao_matriz,
    verificar_coerencia,
)


def _escrever_baseline(tmp_path: Path, payload: dict) -> Path:
    caminho = tmp_path / "baseline_logreg.json"
    caminho.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return caminho


def test_carregar_config_baseline_le_seed_e_parametros(tmp_path):
    payload = {
        "seed": 42,
        "lr_params": {"C": 1.0, "max_iter": 1000, "solver": "lbfgs"},
        "vectorizer_params": {"lowercase": True, "min_df": 5},
        "metrics_logreg": {"accuracy": 0.4898, "f1_macro": 0.4862},
    }
    caminho = _escrever_baseline(tmp_path, payload)
    config = carregar_config_baseline(caminho)
    assert config["seed"] == 42
    assert config["lr_params"]["C"] == 1.0
    assert config["vectorizer_params"]["min_df"] == 5
    assert config["metrics_versionadas"] == {"accuracy": 0.4898, "f1_macro": 0.4862}


def test_carregar_config_baseline_exige_chaves(tmp_path):
    caminho = _escrever_baseline(tmp_path, {"seed": 42})
    with pytest.raises(ValueError, match="lr_params"):
        carregar_config_baseline(caminho)


def test_verificar_coerencia_aceita_desvio_dentro_da_tolerancia():
    versionadas = {"accuracy": 0.4898, "mae": 0.6819}
    novas = {"accuracy": 0.4903, "mae": 0.6824}  # desvio ~0,0005 (seção 2.4)
    verificar_coerencia(novas, versionadas, tolerancia=0.002)  # não deve levantar


def test_verificar_coerencia_rejeita_desvio_acima_da_tolerancia():
    with pytest.raises(ValueError, match="accuracy"):
        verificar_coerencia({"accuracy": 0.5000}, {"accuracy": 0.4898}, tolerancia=0.002)


def test_verificar_coerencia_aponta_a_metrica_em_conflito():
    with pytest.raises(ValueError, match="rmse"):
        verificar_coerencia({"rmse": 1.2}, {"rmse": 1.06}, tolerancia=0.002)


def test_validar_transcricao_aceita_somas_de_linha_iguais():
    reexecucao = [[1200, 500, 200, 50, 50], [570, 800, 490, 140, 59]]  # somas 2000/2059
    transcrita = [[1239, 512, 218, 45, 45], [568, 796, 495, 141, 59]]  # somas 2059/2059
    # a linha 1 da reexecução difere de propósito (modelos diferentes): só a soma
    # por linha (rótulos do teste, invariante) precisa bater
    with pytest.raises(ValueError, match="soma da linha 1"):
        validar_transcricao_matriz(transcrita, reexecucao)
    reexecucao_ok = [[1200, 500, 200, 50, 109], [570, 800, 490, 140, 59]]  # somas 2059/2059
    validar_transcricao_matriz(transcrita, reexecucao_ok)  # não levanta
