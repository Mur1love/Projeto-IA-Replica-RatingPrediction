"""Consolidação para a apresentação final (Issue 38, Tarefa 24) — RED."""

import json
from pathlib import Path

import pytest
from PIL import Image

from src.evaluation.consolidacao import (
    carregar_modelo_tfidf,
    figura_matrizes_lado_a_lado,
    fmt,
    fmt_tempo,
    media_folds,
    salvar_tabela_csv,
    salvar_tabela_md,
    tabela_classificacao,
    tabela_tabela3_xgboost,
    tabela_tempos,
)

# --- fmt ---------------------------------------------------------------------


def test_fmt_usa_virgula_e_marca_ausente_com_nd():
    assert fmt(0.4898) == "0,4898"
    assert fmt(None) == "n/d"
    assert fmt(10292, ndigits=0) == "10.292"


def test_fmt_tempo_mostra_segundos_e_horas_quando_grande():
    assert fmt_tempo(155.579) == "155,6 s"
    assert fmt_tempo(17287.157) == "17.287 s (≈ 4,8 h)"
    assert fmt_tempo(None) == "n/d"


# --- carregar_modelo_tfidf ----------------------------------------------------


def _escrever_json(tmp_path: Path, nome: str, payload: dict) -> Path:
    caminho = tmp_path / nome
    caminho.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return caminho


def test_carregar_modelo_tfidf_le_json_padronizado(tmp_path):
    payload = {
        "model": "svm",
        "classification": {
            "accuracy": 0.48678585,
            "f1_macro": 0.47604356,
            "f1_weighted": 0.47606924,
            "accuracy_adjacent": 0.85930820,
        },
        "test_metrics": {"mae": 0.70394481, "rmse": 1.09866010, "auc": 0.82639347},
        "timing_seconds": {"search_and_refit": 155.579, "evaluation": 0.004},
        "data": {"n_train": 41171, "n_test": 10292},
    }
    caminho = _escrever_json(tmp_path, "svm_tfidf.json", payload)
    modelo = carregar_modelo_tfidf(caminho)
    assert modelo["nome_arquivo"] == "svm_tfidf.json"
    assert modelo["acuracia"] == pytest.approx(0.48678585)
    assert modelo["f1_macro"] == pytest.approx(0.47604356)
    assert modelo["acc_adjacent"] == pytest.approx(0.85930820)
    assert modelo["auc"] == pytest.approx(0.82639347)
    assert modelo["tempo_busca_s"] == pytest.approx(155.579)
    assert modelo["ambiente"] is None  # json sem registro de ambiente


def test_carregar_modelo_tfidf_le_json_do_baseline_com_acc_externo(tmp_path):
    payload = {
        "seed": 42,
        "lr_params": {"C": 1.0, "max_iter": 1000},
        "metrics_logreg": {"accuracy": 0.48979790, "f1_macro": 0.48618654, "mae": 0.68188884, "rmse": 1.06191900},
    }
    caminho = _escrever_json(tmp_path, "baseline_logreg.json", payload)
    modelo = carregar_modelo_tfidf(caminho, acc_adjacente_externa=0.870114)
    assert modelo["acc_adjacent"] == pytest.approx(0.870114)
    assert modelo["f1_weighted"] is None
    assert modelo["auc"] is None
    assert modelo["tempo_busca_s"] is None


def test_carregar_modelo_tfidf_exige_acc_adjacente_para_o_baseline(tmp_path):
    payload = {"seed": 42, "metrics_logreg": {"accuracy": 0.4898, "f1_macro": 0.4862, "mae": 0.6819, "rmse": 1.0619}}
    caminho = _escrever_json(tmp_path, "baseline_logreg.json", payload)
    with pytest.raises(ValueError, match="acc_adjacente_externa"):
        carregar_modelo_tfidf(caminho)


# --- media_folds --------------------------------------------------------------


def test_media_folds_calcula_media_e_desvio_amostral(tmp_path):
    linhas = ["fold,mae,rmse,auc"]
    linhas += [f"{i},{i},2.0,0.8" for i in range(1, 6)]  # mae 1..5 → média 3, dp amostral 1,5811
    (tmp_path / "folds.csv").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    agregados = media_folds(tmp_path / "folds.csv")
    media, desvio = agregados["mae"]
    assert media == pytest.approx(3.0)
    assert desvio == pytest.approx(1.5811388, abs=1e-5)
    assert agregados["auc"] == (pytest.approx(0.8), pytest.approx(0.0))


def test_media_folds_ignora_colunas_de_contagem(tmp_path):
    (tmp_path / "folds.csv").write_text(
        "fold,n_train,n_test,mae\n1,32936,8235,0.7\n2,32937,8234,0.8\n", encoding="utf-8"
    )
    agregados = media_folds(tmp_path / "folds.csv")
    assert set(agregados) == {"mae"}


# --- tabelas -------------------------------------------------------------------


def test_tabela_classificacao_monta_linhas_na_ordem_e_marca_nd():
    modelos = [
        {"nome": "LR", "acuracia": 0.4898, "f1_macro": 0.4862, "acc_adjacent": 0.8701,
         "f1_weighted": None, "mae": 0.6819, "rmse": 1.0619, "auc": None, "fonte": "a.json"},
        {"nome": "SVM", "acuracia": 0.4868, "f1_macro": 0.4760, "acc_adjacent": 0.8593,
         "f1_weighted": 0.4761, "mae": 0.7039, "rmse": 1.0987, "auc": 0.8264, "fonte": "b.json"},
    ]
    linhas = tabela_classificacao(modelos)
    assert [l["Modelo"] for l in linhas] == ["LR", "SVM"]
    assert linhas[0]["Acurácia"] == "0,4898"
    assert linhas[0]["AUC (4–5 estrelas)"] == "n/d"
    assert linhas[1]["Acc±1"] == "0,8593"


def test_tabela_tabela3_xgboost_compara_artigo_e_replica_com_virgula():
    folds = {"mae": (0.73923400, 0.00770000), "rmse": (1.14804433, 0.01280000), "auc": (0.80880400, 0.00370000)}
    teste = {"mae": 0.73435678, "rmse": 1.14470001, "auc": 0.81169694}
    artigo = {"mae": (0.9499, 0.0047), "rmse": (1.3721, 0.0055), "auc": (0.7390, 0.0046)}
    linhas = tabela_tabela3_xgboost(folds, teste, artigo=artigo)
    por_metrica = {l["Métrica"]: l for l in linhas}
    assert por_metrica["MAE (estrelas)"]["Artigo (Tabela 3, 58 features)"] == "0,9499 ± 0,0047"
    assert por_metrica["MAE (estrelas)"]["XGBoost + TF-IDF (5 folds)"] == "0,7392 ± 0,0077"
    assert por_metrica["AUC"]["XGBoost + TF-IDF (teste oficial)"] == "0,8117"
    assert por_metrica["RMSE (estrelas)"]["Δ (folds − artigo)"] == "-0,2241"


def test_tabela_tempos_formata_com_virgula():
    registros = [
        {"modelo": "SVM", "ambiente": "Colab", "busca_s": 155.579, "folds_s": None, "observacao": ""},
        {"modelo": "XGBoost", "ambiente": "local", "busca_s": 17287.157, "folds_s": 4183.3, "observacao": "n_jobs=2"},
    ]
    linhas = tabela_tempos(registros)
    assert linhas[0]["Busca + refit"] == "155,6 s"
    assert linhas[1]["Busca + refit"] == "17.287 s (≈ 4,8 h)"
    assert linhas[1]["Folds + artefatos"] == "4.183 s (≈ 1,2 h)"
    assert linhas[1]["Ambiente"] == "local"


# --- persistência ---------------------------------------------------------------


def test_salvar_tabela_csv_usa_ponto(tmp_path):
    linhas = [{"Modelo": "LR", "Acurácia": "0,4898", "Acc±1": "0,8701"}]
    caminho = tmp_path / "t.csv"
    salvar_tabela_csv(linhas, caminho)
    texto = caminho.read_text(encoding="utf-8")
    assert "Modelo;Acurácia;Acc±1" in texto  # separador ';' para Excel pt-BR
    assert "LR;0.4898;0.8701" in texto


def test_salvar_tabela_md_usa_virgula_e_alinhamento(tmp_path):
    linhas = [{"Modelo": "LR", "Acurácia": "0,4898"}, {"Modelo": "SVM", "Acurácia": "0,4868"}]
    caminho = tmp_path / "t.md"
    salvar_tabela_md(linhas, caminho, titulo="T", colunas_numericas={"Acurácia"})
    texto = caminho.read_text(encoding="utf-8")
    assert "# T" in texto
    assert "| Modelo | Acurácia |" in texto
    assert "| --- | ---: |" in texto
    assert "| LR | 0,4898 |" in texto


# --- figura ---------------------------------------------------------------------


def _criar_pngs(tmp_path: Path, nomes: list[str], tamanho=(20, 10)) -> list[Path]:
    caminhos = []
    for i, nome in enumerate(nomes):
        p = tmp_path / nome
        Image.new("RGB", (tamanho[0] + i, tamanho[1]), "white").save(p)
        caminhos.append(p)
    return caminhos


def test_figura_lado_a_lado_monta_grid_de_2_linhas(tmp_path):
    paineis = _criar_pngs(tmp_path, [f"m{i}.png" for i in range(5)])
    saida = tmp_path / "lado_a_lado.png"
    figura_matrizes_lado_a_lado(paineis, saida, altura=400, titulo="Matrizes")
    with Image.open(saida) as im:
        largura, altura_im = im.size
    assert altura_im >= 2 * 400  # duas linhas com painéis de 400 px
    assert largura >= 3 * 400  # três colunas


def test_figura_lado_a_lado_exige_todos_os_paineis(tmp_path):
    paineis = _criar_pngs(tmp_path, ["m0.png", "m1.png"])
    falta = tmp_path / "falta.png"
    with pytest.raises(FileNotFoundError, match="falta.png"):
        figura_matrizes_lado_a_lado([*paineis, falta], tmp_path / "saida.png")


# --- CLI ---------------------------------------------------------------------------

MODELO_PADRONIZADO = {
    "model": "x",
    "classification": {"accuracy": 0.5, "f1_macro": 0.49, "f1_weighted": 0.49, "accuracy_adjacent": 0.86},
    "test_metrics": {"mae": 0.7, "rmse": 1.1, "auc": 0.82},
    "timing_seconds": {"search_and_refit": 100.0, "folds_fit_total_s": 20.0},
    "data": {"n_train": 41171, "n_test": 10292},
    "environment": {"colab": False},
}


def _fixture_repo(tmp_path: Path) -> tuple[Path, Path, Path]:
    metrics = tmp_path / "metrics"
    figures = tmp_path / "figures"
    out = tmp_path / "consolidado"
    metrics.mkdir(); figures.mkdir()

    baseline = {
        "seed": 42,
        "metrics_logreg": {"accuracy": 0.4898, "f1_macro": 0.4862, "mae": 0.6819, "rmse": 1.0619},
    }
    (metrics / "baseline_logreg.json").write_text(json.dumps(baseline), encoding="utf-8")
    (metrics / "baseline_logreg_acc_adjacent.json").write_text(
        json.dumps({"metrics": {"accuracy_adjacent": 0.8699},
                    "matriz_versionada_png": {"acc_adjacente": 0.8702},
                    "fit_seconds": 18.8}), encoding="utf-8"
    )
    for nome in ("svm_tfidf", "xgboost_tfidf", "gradient_boosting_tfidf", "random_forest_tfidf"):
        payload = dict(MODELO_PADRONIZADO)
        payload["model"] = nome
        payload["timing_seconds"] = dict(MODELO_PADRONIZADO["timing_seconds"])
        (metrics / f"{nome}.json").write_text(json.dumps(payload), encoding="utf-8")
        folds = "fold,n_train,n_test,mae,rmse,auc\n" + "\n".join(
            f"{i},32937,8234,{0.75 - 0.01 * i:.4f},{1.15 - 0.01 * i:.4f},{0.80 + 0.01 * i:.4f}"
            for i in range(1, 6)
        )
        (metrics / f"{nome}_folds.csv").write_text(folds + "\n", encoding="utf-8")
        Image.new("RGB", (20, 10), "white").save(figures / f"confusion_matrix_{nome}.png")
    Image.new("RGB", (20, 10), "white").save(figures / "confusion_matrix_logreg.png")
    return metrics, figures, out


def test_cli_gera_tabelas_e_figura(tmp_path, caplog):
    import logging

    metrics, figures, out = _fixture_repo(tmp_path)
    from scripts import consolidar_apresentacao

    with caplog.at_level(logging.INFO):
        rc = consolidar_apresentacao.main([
            "--metrics-dir", str(metrics), "--figures-dir", str(figures), "--output-dir", str(out),
        ])
    assert rc == 0
    nomes = {p.name for p in out.rglob("*")}
    assert {"consolidacao_classificacao_tfidf.csv", "consolidacao_classificacao_tfidf.md",
            "consolidacao_tabela3_xgboost.csv", "consolidacao_tabela3_xgboost.md",
            "consolidacao_tempos_treinamento.csv", "consolidacao_tempos_treinamento.md"} <= nomes
    classificacao = (out / "metrics" / "consolidacao_classificacao_tfidf.md").read_text(encoding="utf-8")
    assert "0,4898" in classificacao and "0,8702" in classificacao  # LR: Acc±1 da matriz versionada
    tabela3 = (out / "metrics" / "consolidacao_tabela3_xgboost.md").read_text(encoding="utf-8")
    assert "0,9499 ± 0,0047" in tabela3
    assert (out / "figures" / "confusion_matrices_lado_a_lado.png").exists()
    saida_log = caplog.text
    assert "consolidacao_classificacao_tfidf.md" in saida_log
