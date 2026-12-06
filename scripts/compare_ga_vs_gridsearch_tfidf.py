"""Algoritmo Genético (DEAP) vs. GridSearchCV no LinearSVC com TF-IDF.

Exemplos (a partir da raiz do repositório)::

    python scripts/compare_ga_vs_gridsearch_tfidf.py --sample-n 2000   # teste rápido (não versionar)
    python scripts/compare_ga_vs_gridsearch_tfidf.py --n-jobs 6        # base completa

Grava, na base completa, em ``results/``:

* ``metrics/ga_vs_gridsearch_tfidf.json``  (tudo: protocolo, espaço, métodos, histórico do AG);
* ``metrics/ga_vs_gridsearch_tfidf.csv``   (uma linha por método);
* ``metrics/ga_history_tfidf.csv``         (melhor/média por geração);
* ``figures/ga_vs_gridsearch_f1.png``, ``ga_vs_gridsearch_cost.png``, ``ga_convergence_tfidf.png``.

No modo rápido (``--sample-n``) a saída vai para ``results/sample/`` (nunca versionada).
Requer ``pip install deap``.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.search_comparison import save_search_figures  # noqa: E402
from src.models.genetic_search import GAConfig, grid_size, run_comparison, save_comparison  # noqa: E402
from src.models.tfidf_protocol import DEFAULT_SEED, load_tfidf_data, subsample  # noqa: E402

logger = logging.getLogger("compare_ga_vs_gridsearch_tfidf")
RAIZ = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    d = GAConfig()
    p = argparse.ArgumentParser(description="AG (DEAP) vs. GridSearchCV — LinearSVC + TF-IDF.")
    p.add_argument("--processed-dir", type=Path, default=RAIZ / "data" / "processed",
                   help="pasta com tfidf_train.npz, tfidf_test.npz e os rótulos (Issue 6)")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="pasta de saída; padrão: results/ (ou results/sample/ com --sample-n)")
    p.add_argument("--reference-json", type=Path, default=RAIZ / "results" / "metrics" / "svm_tfidf.json",
                   help="resultado da TAREFA 16 (RandomizedSearchCV) usado como referência")
    p.add_argument("--sample-n", type=int, default=None, help="execução rápida com ~N linhas de treino")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--n-jobs", type=int, default=-1, help="processos (padrão: todos os núcleos)")
    p.add_argument("--pop-size", type=int, default=d.pop_size, help="tamanho da população do AG")
    p.add_argument("--generations", type=int, default=d.n_generations, help="gerações do AG (além da inicial)")
    p.add_argument("--no-random", action="store_true",
                   help="não roda a busca aleatória com o mesmo orçamento do AG")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        data = load_tfidf_data(args.processed_dir)
        if args.sample_n:
            data = subsample(data, args.sample_n, args.seed)
        config = GAConfig(pop_size=args.pop_size, n_generations=args.generations)
        logger.info("treino=%d teste=%d colunas=%d | grid=%d candidatos | AG=%d indivíduos x %d gerações",
                    data.x_train.shape[0], data.x_test.shape[0], data.n_features,
                    grid_size(), config.pop_size, config.n_generations + 1)
        result = run_comparison(data, ga_config=config, seed=args.seed, n_jobs=args.n_jobs,
                                run_random=not args.no_random, reference_json=args.reference_json)
    except (FileNotFoundError, ValueError, ImportError) as exc:
        p.error(str(exc))

    out_dir = args.output_dir or (RAIZ / "results" / ("sample" if args.sample_n else ""))
    caminhos = save_comparison(result, out_dir)
    caminhos.update(save_search_figures(result, out_dir))

    for nome, m in result["methods"].items():
        t = m["timing_seconds"]
        logger.info("%-44s CV f1=%.4f | teste f1=%.4f acc=%.4f acc±1=%.4f | %3d avaliações | %.1f s",
                    m["label"], m["cv_f1_macro"]["mean"], m["test_metrics"]["f1_macro"],
                    m["test_metrics"]["accuracy"], m["test_metrics"]["accuracy_adjacent"],
                    m["n_model_evaluations"], t["search"])
    for nome, caminho in caminhos.items():
        logger.info("gravado: %s", caminho)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
