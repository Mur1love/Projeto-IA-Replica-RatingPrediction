"""Consolidação dos resultados para a apresentação final (Issue 38, Tarefa 24).

Exemplos (a partir da raiz do repositório)::

    python scripts/consolidar_apresentacao.py                 # artefatos em results/
    python scripts/consolidar_apresentacao.py --skip-figure   # só as tabelas

Grava em ``results/``:

* ``metrics/consolidacao_classificacao_tfidf.{csv,md}`` — Acurácia, F1 macro, Acc±1,
  F1 weighted, MAE, RMSE e AUC de todos os modelos TF-IDF no teste oficial;
* ``metrics/consolidacao_tabela3_xgboost.{csv,md}`` — Tabela 3 do artigo (XGBoost com
  as 58 features) × XGBoost + TF-IDF da réplica (5 folds e teste oficial);
* ``metrics/consolidacao_tempos_treinamento.{csv,md}`` — tempos de treino e ambientes;
* ``figures/confusion_matrices_lado_a_lado.png`` — as 5 matrizes de confusão no
  teste oficial, lado a lado, prontas para slide.

A tabela de classificação usa o Acc±1 da Regressão Logística registrado pela
verificação ``scripts/verify_baseline_acc_adjacent.py`` (o JSON da Issue 7 não o tem).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.consolidacao import (  # noqa: E402
    ARTICLE_XGBOOST_TABELA3,
    carregar_modelo_tfidf,
    figura_matrizes_lado_a_lado,
    media_folds,
    salvar_tabela_csv,
    salvar_tabela_md,
    tabela_classificacao,
    tabela_tabela3_xgboost,
    tabela_tempos,
)

logger = logging.getLogger("consolidar_apresentacao")
RAIZ = Path(__file__).resolve().parents[1]

# Ordem fixa (acurácia decrescente no teste oficial): baseline LR, SVM, GBT, XGB, RF.
ROTULOS = [
    ("baseline_logreg.json", "Regressão Logística + TF-IDF (baseline)"),
    ("svm_tfidf.json", "SVM linear (LinearSVC) + TF-IDF"),
    ("gradient_boosting_tfidf.json", "Gradient Boosting + TF-IDF"),
    ("xgboost_tfidf.json", "XGBoost + TF-IDF"),
    ("random_forest_tfidf.json", "Random Forest + TF-IDF"),
]

PAINEL_POR_MODELO = {
    "baseline_logreg.json": "confusion_matrix_logreg.png",
    "svm_tfidf.json": "confusion_matrix_svm_tfidf.png",
    "gradient_boosting_tfidf.json": "confusion_matrix_gradient_boosting_tfidf.png",
    "xgboost_tfidf.json": "confusion_matrix_xgboost_tfidf.png",
    "random_forest_tfidf.json": "confusion_matrix_random_forest_tfidf.png",
}


def _ambiente_legivel(modelo: dict) -> str:
    if modelo["ambiente"]:
        return modelo["ambiente"]
    return "local"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Consolida métricas e figuras para a apresentação (Issue 38).")
    p.add_argument("--metrics-dir", type=Path, default=RAIZ / "results" / "metrics")
    p.add_argument("--figures-dir", type=Path, default=RAIZ / "results" / "figures")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="pasta de saída; padrão: results/ (metrics/ e figures/ internos)")
    p.add_argument("--acc-json", type=Path, default=None,
                   help="verificação do Acc±1 da LR; padrão: <metrics-dir>/baseline_logreg_acc_adjacent.json")
    p.add_argument("--skip-figure", action="store_true", help="não montar a figura lado a lado")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.acc_json is None:
        args.acc_json = args.metrics_dir / "baseline_logreg_acc_adjacent.json"

    saida = args.output_dir or RAIZ / "results"
    dir_metrics = saida / "metrics"
    dir_figures = saida / "figures"

    acc_lr: float | None = None
    if args.acc_json.is_file():
        import json

        verificacao = json.loads(args.acc_json.read_text(encoding="utf-8"))
        # Preferência pelo Acc±1 da matriz versionada da Issue 7 (coerente com as
        # demais métricas versionadas da LR); a reexecução fica como corroboração.
        acc_lr = verificacao.get("matriz_versionada_png", {}).get("acc_adjacente") or \
            verificacao["metrics"]["accuracy_adjacent"]

    modelos = []
    for arquivo, rotulo in ROTULOS:
        caminho = args.metrics_dir / arquivo
        externo = acc_lr if arquivo == "baseline_logreg.json" else None
        modelo = carregar_modelo_tfidf(caminho, acc_adjacente_externa=externo)
        modelo["nome"] = rotulo
        modelos.append(modelo)

    # 1) Classificação: todos os modelos TF-IDF no teste oficial.
    linhas = tabela_classificacao(modelos)
    c1 = salvar_tabela_csv(linhas, dir_metrics / "consolidacao_classificacao_tfidf.csv")
    m1 = salvar_tabela_md(linhas, dir_metrics / "consolidacao_classificacao_tfidf.md",
                          "Classificação no teste oficial — modelos TF-IDF (10.292 avaliações)")

    # 2) Tabela 3 do artigo × XGBoost + TF-IDF (5 folds e teste oficial).
    folds_xgb = media_folds(args.metrics_dir / "xgboost_tfidf_folds.csv")
    xgb = next(m for m in modelos if m["nome_arquivo"] == "xgboost_tfidf.json")
    linhas = tabela_tabela3_xgboost(
        {k: folds_xgb[k] for k in ("mae", "rmse", "auc")},
        {"mae": xgb["mae"], "rmse": xgb["rmse"], "auc": xgb["auc"]},
        artigo=ARTICLE_XGBOOST_TABELA3,
    )
    c2 = salvar_tabela_csv(linhas, dir_metrics / "consolidacao_tabela3_xgboost.csv")
    m2 = salvar_tabela_md(linhas, dir_metrics / "consolidacao_tabela3_xgboost.md",
                          "Tabela 3 do artigo × XGBoost + TF-IDF da réplica")

    # 3) Tempos de treino e ambientes.
    registros = [{
        "modelo": "Regressão Logística + TF-IDF (baseline)",
        "ambiente": "local (verificação desta tarefa)",
        "busca_s": _fit_lr(args.metrics_dir / "baseline_logreg_acc_adjacent.json"),
        "observacao": "treino único, sem busca",
    }]
    for m in modelos[1:]:
        obs = "busca exaustiva (7 candidatos)" if "svm" in m["nome_arquivo"] else ""
        registros.append({
            "modelo": m["nome"],
            "ambiente": _ambiente_legivel(m),
            "busca_s": m["tempo_busca_s"],
            "folds_s": m["tempo_folds_s"],
            "observacao": obs,
        })
    linhas = tabela_tempos(registros)
    c3 = salvar_tabela_csv(linhas, dir_metrics / "consolidacao_tempos_treinamento.csv")
    m3 = salvar_tabela_md(linhas, dir_metrics / "consolidacao_tempos_treinamento.md",
                          "Tempos de treinamento — modelos TF-IDF")

    gravados = [c1, m1, c2, m2, c3, m3]

    # 4) Matrizes de confusão lado a lado.
    if not args.skip_figure:
        paineis = [args.figures_dir / PAINEL_POR_MODELO[a] for a, _ in ROTULOS]
        fig = figura_matrizes_lado_a_lado(paineis, dir_figures / "confusion_matrices_lado_a_lado.png")
        gravados.append(fig)

    for caminho in gravados:
        logger.info("gravado: %s", caminho)
    return 0


def _fit_lr(acc_json: Path) -> float | None:
    """Tempo de treino da LR registrado pela verificação (treino único)."""
    import json

    if not Path(acc_json).is_file():
        return None
    return json.loads(acc_json.read_text(encoding="utf-8")).get("fit_seconds")


if __name__ == "__main__":
    raise SystemExit(main())
