"""Verificação do Acc±1 da Regressão Logística do baseline (Issue 38, Tarefa 24).

O ``baseline_logreg.json`` da Issue 7 não registra ``accuracy_adjacent`` (Acc±1) nem
matriz de confusão — elas só existiam na figura ``confusion_matrix_logreg.png``. Este
script reajusta a mesma Regressão Logística (mesmos parâmetros de ``lr_params`` e
``vectorizer_params``, mesma semente) sobre a matriz TF-IDF da Issue 6 e avalia no
teste oficial, para registrar o Acc±1 com evidência reproduzível.

A coerência com o JSON versionado é conferida dentro de 0,003 (a mesma configuração
varia ~0,001–0,002 entre ambientes; observado aqui |ΔRMSE| = 0,0023; ver
``docs/diferencas.md``, seção 2.4).

Exemplo (a partir da raiz do repositório)::

    python scripts/verify_baseline_acc_adjacent.py

Grava em ``results/metrics/baseline_logreg_acc_adjacent.json``:
métricas completas (``compute_all_metrics``), matriz de confusão 5x5, tempo de treino
e referência ao JSON da Issue 7.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import sklearn  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import confusion_matrix  # noqa: E402

from src.evaluation.metrics import compute_all_metrics  # noqa: E402
from src.models.tfidf_protocol import load_tfidf_data  # noqa: E402

logger = logging.getLogger("verify_baseline_acc_adjacent")
RAIZ = Path(__file__).resolve().parents[1]
TOLERANCIA = 0.003  # desvios observados entre ambientes na mesma configuração: até ~0,0023
# (seção 2.4 de docs/diferencas.md: a mesma LR variou 0,4898 → 0,4888 entre máquinas)

# Matriz de confusão do JSON versionado da Issue 7, transcrita de
# results/figures/confusion_matrix_logreg.png (linhas = nota real 1..5,
# colunas = nota predita 1..5). A soma de cada linha (rótulos do teste) é
# invariante entre execuções e é validada contra a matriz da reexecução.
MATRIZ_VERSIONADA_PNG = [
    [1239, 512, 218, 45, 45],
    [568, 796, 495, 141, 59],
    [257, 509, 752, 420, 120],
    [72, 172, 419, 810, 584],
    [51, 63, 93, 408, 1444],
]


def validar_transcricao_matriz(
    transcrita: list[list[int]], matriz_reexecucao: np.ndarray
) -> None:
    """Confere que a transcrição da figura versionada é consistente.

    As somas das linhas (avaliações por nota real) são invariantes entre
    execuções; ``ValueError`` nomeia a linha divergente.
    """
    somas_transcritas = [sum(linha) for linha in transcrita]
    somas_reexecucao = np.asarray(matriz_reexecucao).sum(axis=1).tolist()
    for i, (transcrita_i, reexecucao_i) in enumerate(zip(somas_transcritas, somas_reexecucao), start=1):
        if transcrita_i != reexecucao_i:
            raise ValueError(
                f"transcrição da matriz versionada inconsistente: soma da linha {i} "
                f"({transcrita_i}) difere da reexecução ({int(reexecucao_i)})"
            )


def carregar_config_baseline(caminho_json: Path) -> dict:
    """Lê o JSON da Issue 7 e devolve a configuração necessária para o reajuste.

    Levanta ``ValueError`` com o nome da chave que faltou.
    """
    payload = json.loads(Path(caminho_json).read_text(encoding="utf-8"))
    faltando = [k for k in ("seed", "lr_params", "vectorizer_params", "metrics_logreg") if k not in payload]
    if faltando:
        raise ValueError(f"{caminho_json}: chaves ausentes: {faltando}")
    return {
        "seed": payload["seed"],
        "lr_params": payload["lr_params"],
        "vectorizer_params": payload["vectorizer_params"],
        "metrics_versionadas": {
            k: payload["metrics_logreg"][k]
            for k in ("accuracy", "f1_macro", "mae", "rmse")
            if k in payload["metrics_logreg"]
        },
    }


def verificar_coerencia(
    novas: dict[str, float],
    versionadas: dict[str, float],
    *,
    tolerancia: float = TOLERANCIA,
) -> None:
    """Confere métrica a métrica; ``ValueError`` nomeia a métrica fora da tolerância."""
    desvios = {k: abs(novas[k] - v) for k, v in versionadas.items() if k in novas}
    excedidos = {k: d for k, d in desvios.items() if d > tolerancia}
    if excedidos:
        detalhe = ", ".join(f"{k}: |Δ|={d:.4f}" for k, d in excedidos.items())
        raise ValueError(
            f"reexecução diverge do JSON versionado ({detalhe}); tolerância {tolerancia}. "
            "A mesma configuração varia ~0,001 entre ambientes (docs/diferencas.md, seção 2.4); "
            "investigue antes de confiar nesta verificação."
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Reajusta a LR do baseline e registra Acc±1.")
    p.add_argument("--processed-dir", type=Path, default=RAIZ / "data" / "processed",
                   help="pasta com tfidf_train.npz, tfidf_test.npz e os rótulos (Issue 6)")
    p.add_argument("--baseline-json", type=Path, default=RAIZ / "results" / "metrics" / "baseline_logreg.json")
    p.add_argument("--output", type=Path, default=RAIZ / "results" / "metrics" / "baseline_logreg_acc_adjacent.json")
    p.add_argument("--tolerancia", type=float, default=TOLERANCIA)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config = carregar_config_baseline(args.baseline_json)
    logger.info("config da Issue 7: lr_params=%s seed=%s", config["lr_params"], config["seed"])

    data = load_tfidf_data(args.processed_dir, train_csv=RAIZ / "data" / "raw" / "train.csv",
                           test_csv=RAIZ / "data" / "raw" / "test.csv")
    params = config["lr_params"]
    modelo = LogisticRegression(
        C=params["C"], max_iter=params["max_iter"], random_state=config["seed"]
    )
    t0 = time.perf_counter()
    modelo.fit(data.x_train, data.y_train)
    fit_seconds = time.perf_counter() - t0

    y_pred = modelo.predict(data.x_test)
    metricas = compute_all_metrics(data.y_test, y_pred)
    verificar_coerencia(metricas, config["metrics_versionadas"], tolerancia=args.tolerancia)
    logger.info("coerência com %s ok (|Δ| ≤ %s)", args.baseline_json.name, args.tolerancia)

    matriz = confusion_matrix(data.y_test, y_pred, labels=[0, 1, 2, 3, 4])
    indices = np.arange(5)
    adjacente = np.abs(indices[:, None] - indices[None, :]) <= 1  # |nota real − predita| ≤ 1
    validar_transcricao_matriz(MATRIZ_VERSIONADA_PNG, matriz)
    matriz_png = np.array(MATRIZ_VERSIONADA_PNG)
    evidencia = {
        "source_json": str(args.baseline_json.relative_to(RAIZ)),
        "seed": config["seed"],
        "lr_params": params,
        "n_train": int(data.x_train.shape[0]),
        "n_test": int(data.x_test.shape[0]),
        "sklearn_version": sklearn.__version__,
        "fit_seconds": round(fit_seconds, 3),
        "accuracy_versionada": config["metrics_versionadas"].get("accuracy"),
        "metrics": metricas,
        "confusion_matrix": matriz.tolist(),
        "acc_adjacent_from_confusion": float(matriz[adjacente].sum() / matriz.sum()),
        "matriz_versionada_png": {
            "fonte": "results/figures/confusion_matrix_logreg.png (Issue 7, transcrita e validada por soma de linhas)",
            "matriz": MATRIZ_VERSIONADA_PNG,
            "acc_adjacente": float(matriz_png[adjacente].sum() / matriz_png.sum()),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidencia, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    logger.info("Acurácia %.4f | F1 macro %.4f | Acc±1 %.4f | MAE %.4f | RMSE %.4f | treino %.1f s",
                metricas["accuracy"], metricas["f1_macro"], metricas["accuracy_adjacent"],
                metricas["mae"], metricas["rmse"], fit_seconds)
    logger.info("evidência → %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
