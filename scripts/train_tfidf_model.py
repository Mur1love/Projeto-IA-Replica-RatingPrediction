from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.tfidf_protocol import (  # noqa: E402
    DEFAULT_N_ITER,
    DEFAULT_SEED,
    MIN_SAMPLE,
    MODEL_NAMES,
    MODELS,
    load_tfidf_data,
    run_tfidf_protocol,
    save_result,
    subsample,
)

logger = logging.getLogger("train_tfidf_model")
RAIZ = Path(__file__).resolve().parents[1]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Protocolo uniforme com TF-IDF (5-fold CV, F1-macro).")
    p.add_argument("--model", required=True, choices=MODEL_NAMES, help="modelo a treinar")
    p.add_argument("--n-iter", type=int, default=DEFAULT_N_ITER,
                   help=f"candidatos do RandomizedSearchCV (padrão: {DEFAULT_N_ITER})")
    p.add_argument("--n-jobs", type=int, default=-1, help="processos paralelos (padrão: -1 = todos)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="semente da busca e dos modelos")
    p.add_argument("--sample-n", type=int, default=None,
                   help=f"modo rápido: ~N linhas de treino e N/4 de teste (mín. {MIN_SAMPLE})")
    p.add_argument("--processed-dir", type=Path, default=RAIZ / "data" / "processed",
                   help="pasta com tfidf_train.npz, tfidf_test.npz e os .npy")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="pasta de saída; padrão: results/ ou results/sample/")
    p.add_argument("--train", type=Path, default=RAIZ / "data" / "raw" / "train.csv",
                   help="usado só para gerar o TF-IDF se ele não existir")
    p.add_argument("--test", type=Path, default=RAIZ / "data" / "raw" / "test.csv")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.n_iter <= 0:
        parser.error("--n-iter deve ser positivo")
    if args.sample_n is not None and args.sample_n < MIN_SAMPLE:
        parser.error(f"--sample-n deve ser >= {MIN_SAMPLE}")

    csvs = (args.train, args.test) if args.train.is_file() and args.test.is_file() else (None, None)
    try:
        data = load_tfidf_data(args.processed_dir, train_csv=csvs[0], test_csv=csvs[1])
        if args.sample_n:
            data = subsample(data, args.sample_n, args.seed)
        result = run_tfidf_protocol(
            MODELS[args.model], data, n_iter=args.n_iter, seed=args.seed, n_jobs=args.n_jobs
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    out_dir = args.output_dir or (RAIZ / "results" / ("sample" if args.sample_n else ""))
    path = save_result(result, out_dir)

    m = result["test_metrics"]
    logger.info("%s + TF-IDF | treino=%d teste=%d colunas=%d | %d candidato(s)",
                args.model, result["data"]["n_train"], result["data"]["n_test"],
                result["data"]["n_features"], result["protocol"]["n_candidates_evaluated"])
    logger.info("melhores parâmetros: %s", result["best_params"])
    logger.info("CV F1-macro: %.4f ± %.4f", result["cv_f1_macro"]["mean"], result["cv_f1_macro"]["std"])
    logger.info("Teste: acc=%.4f f1_macro=%.4f MAE=%.4f RMSE=%.4f AUC=%.4f",
                m["accuracy"], m["f1_macro"], m["mae"], m["rmse"], m["auc"])
    logger.info("-> %s", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
