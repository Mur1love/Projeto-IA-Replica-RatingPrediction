"""Script local de artefatos da Tarefa 18 (Issue 34)."""

import ast
import json
import math
from pathlib import Path

from scripts.generate_xgboost_tfidf_artifacts import (
    RAIZ,
    SHAP_SAMPLE_N,
    _json_ok,
    build_parser,
)


def test_defaults_apontam_para_os_arquivos_da_tarefa():
    args = build_parser().parse_args([])
    assert args.processed_dir == RAIZ / "data" / "processed"
    assert args.search_json == RAIZ / "results" / "metrics" / "xgboost_tfidf_cv.json"
    assert args.shap_sample_n == SHAP_SAMPLE_N == 1000
    assert args.n_jobs == 2


def test_json_ok_serializa_numpy_e_nan():
    import numpy as np

    payload = _json_ok({
        "mae": np.float64(0.7344),
        "n": np.int64(41171),
        "vazio": float("nan"),
        "lista": [np.float32(1.5), float("inf")],
        "aninhado": {"x": np.float64(2.0)},
    })
    assert payload["mae"] == 0.7344 and isinstance(payload["mae"], float)
    assert payload["n"] == 41171 and isinstance(payload["n"], int)
    assert payload["vazio"] is None
    assert math.isinf(payload["lista"][1])
    assert payload["aninhado"] == {"x": 2.0}


def test_chaves_do_payload_do_notebook_estao_presentes():
    """O JSON completo deve ter o mesmo schema do payload da célula 5."""
    json_path = RAIZ / "results" / "metrics" / "xgboost_tfidf.json"
    if not json_path.is_file():
        return  # artefato é gerado localmente; sem ele, nada a conferir
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    for chave in (
        "model", "features", "protocol", "data", "param_grid", "best_params",
        "cv_f1_macro", "test_metrics", "classification",
        "comparison_with_article_table3", "folds_mean", "versions", "timing_seconds",
    ):
        assert chave in payload, f"faltando {chave}"
    assert payload["model"] == "xgboost"
    assert payload["data"]["n_train"] == 41171


def test_sintaxe_valida_do_script():
    caminho = Path("scripts/generate_xgboost_tfidf_artifacts.py")
    ast.parse(caminho.read_text(encoding="utf-8"))
