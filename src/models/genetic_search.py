"""Algoritmo Genético (DEAP) vs. GridSearchCV no pipeline TF-IDF (LinearSVC).

Atende ao pedido do professor de comparar uma busca bioinspirada com o
``GridSearchCV``. Escolheu-se o **Algoritmo Genético** porque ele lida de forma
nativa com espaços mistos (contínuos em escala log e categóricos).

Protocolo (idêntico ao das Tarefas 6/18/19/20/21/34):

* matrizes ``tfidf_train.npz`` / ``tfidf_test.npz`` da Issue 6 (28.500 colunas);
* os **mesmos 5 folds** ``StratifiedKFold(5, shuffle=True, random_state=42)`` só no treino;
* ``scoring="f1_macro"``;
* o melhor modelo de cada método é reajustado no treino completo e avaliado **uma única vez**
  no teste oficial.

Os três métodos buscam no **mesmo espaço** (``SPACE``):

* ``GridSearchCV``: o produto cartesiano de ``GRID`` (discretização do espaço);
* **AG**: busca no espaço contínuo/categórico, com cache de candidatos repetidos;
* ``RandomizedSearchCV`` com o **mesmo número de avaliações do AG** (linha de base justa),
  além da referência da TAREFA 16 (``results/metrics/svm_tfidf.json``), que usa outro grid.

"Avaliação de modelo" = um candidato de hiperparâmetros avaliado nos 5 folds (5 ajustes).
"""
from __future__ import annotations

import json
import math
import random
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import sklearn
from joblib import Parallel, delayed
from scipy.stats import loguniform
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, ParameterGrid, RandomizedSearchCV

from src.evaluation.metrics import compute_all_metrics
from src.models.article_protocol import compute_fold_metrics, diagnostic_scores
from src.models.tfidf_protocol import (
    CV_SEED,
    DEFAULT_SEED,
    LINEAR_SVC_SPEC,
    N_SPLITS,
    SCORING,
    TfidfData,
    build_cv,
)

METHOD_GRID = "grid"
METHOD_GENETIC = "genetic"
METHOD_RANDOM = "random"
METHODS = (METHOD_GRID, METHOD_GENETIC, METHOD_RANDOM)
METHOD_LABELS = {
    METHOD_GRID: "GridSearchCV",
    METHOD_GENETIC: "Algoritmo Genético",
    METHOD_RANDOM: "RandomizedSearchCV (mesmo orçamento do AG)",
}

# Métricas do teste oficial gravadas por método (as do artigo + as da tarefa).
TEST_KEYS = (
    "f1_macro", "accuracy", "accuracy_adjacent", "mae", "rmse", "auc", "auc_scores",
    "manhattan", "euclidean",
)


# --- espaço de busca ---------------------------------------------------------
@dataclass(frozen=True)
class LogFloat:
    """Gene contínuo em escala logarítmica, ``[low, high]``."""

    name: str
    low: float
    high: float
    digits: int = 4  # algarismos significativos (arredondar evita candidatos "quase iguais")

    def decode(self, gene: float) -> float:
        g = min(max(float(gene), 0.0), 1.0)
        lo, hi = math.log10(self.low), math.log10(self.high)
        return float(f"{10 ** (lo + g * (hi - lo)):.{self.digits}g}")

    @property
    def continuous(self) -> bool:
        return True


@dataclass(frozen=True)
class Choice:
    """Gene categórico: o intervalo [0, 1] é dividido em fatias iguais."""

    name: str
    options: tuple

    def decode(self, gene: float) -> Any:
        g = min(max(float(gene), 0.0), 1.0)
        return self.options[min(int(g * len(self.options)), len(self.options) - 1)]

    @property
    def continuous(self) -> bool:
        return False


# Espaço comum aos três métodos. ``C`` até 3 (e não 10 como na Tarefa 19): a perda ``hinge``
# converge muito devagar com C grande em 28.500 colunas e o ótimo anterior foi C = 0.1.
SPACE: tuple[LogFloat | Choice, ...] = (
    LogFloat("C", 0.003, 3.0),
    LogFloat("tol", 1e-4, 1e-3, digits=3),
    Choice("loss", ("hinge", "squared_hinge")),
    Choice("class_weight", (None, "balanced")),
)

# Discretização do mesmo espaço para o GridSearchCV: 7 x 2 x 2 x 2 = 56 candidatos.
GRID: dict[str, list] = {
    "C": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0],
    "tol": [1e-4, 1e-3],
    "loss": ["hinge", "squared_hinge"],
    "class_weight": [None, "balanced"],
}


def grid_size(grid: Mapping[str, Sequence] = GRID) -> int:
    return len(ParameterGrid(dict(grid)))


def random_distributions(space: Sequence[LogFloat | Choice] = SPACE) -> dict[str, Any]:
    """Distribuições do ``RandomizedSearchCV`` equivalentes ao espaço do AG."""
    dists: dict[str, Any] = {}
    for gene in space:
        dists[gene.name] = (
            loguniform(gene.low, gene.high) if gene.continuous else list(gene.options)
        )
    return dists


def decode(individual: Sequence[float], space: Sequence[LogFloat | Choice] = SPACE) -> dict[str, Any]:
    """Indivíduo (lista de floats em [0, 1]) -> dicionário de hiperparâmetros."""
    if len(individual) != len(space):
        raise ValueError(f"indivíduo com {len(individual)} genes; o espaço tem {len(space)}")
    return {g.name: g.decode(v) for g, v in zip(space, individual)}


def params_key(params: Mapping[str, Any]) -> tuple:
    return tuple((k, params[k]) for k in sorted(params))


# --- avaliação em CV ---------------------------------------------------------
def make_folds(y: np.ndarray, x: Any, n_splits: int = N_SPLITS) -> list[tuple[np.ndarray, np.ndarray]]:
    """Os mesmos folds do ``GridSearchCV`` (``build_cv``: ``random_state=42``), materializados."""
    return [(tr, va) for tr, va in build_cv(n_splits).split(x, y)]


def _fit_fold(params: Mapping[str, Any], x, y, tr: np.ndarray, va: np.ndarray, seed: int) -> float:
    """F1 macro de um candidato em um fold (equivale ao scorer ``f1_macro``)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        est = LINEAR_SVC_SPEC.build_estimator(seed)
        est.set_params(**dict(params))
        est.fit(x[tr], y[tr])
        return float(f1_score(y[va], est.predict(x[va]), average="macro"))


def evaluate_candidates(
    candidates: Sequence[Mapping[str, Any]], x, y, folds, *, seed: int, n_jobs: int | None
) -> list[tuple[float, float]]:
    """(média, desvio) do F1 macro de cada candidato nos folds.

    Paraleliza **candidato x fold**, a mesma granularidade do ``GridSearchCV``, para que a
    comparação de tempo não dependa de como o paralelismo foi organizado.
    """
    if not candidates:
        return []
    tarefas = [(i, tr, va) for i in range(len(candidates)) for tr, va in folds]
    scores = Parallel(n_jobs=n_jobs)(
        delayed(_fit_fold)(candidates[i], x, y, tr, va, seed) for i, tr, va in tarefas
    )
    por_candidato = np.asarray(scores, dtype=float).reshape(len(candidates), len(folds))
    return [(float(r.mean()), float(r.std())) for r in por_candidato]  # std com ddof=0, como o sklearn


# --- Algoritmo Genético (DEAP) ----------------------------------------------
@dataclass(frozen=True)
class GAConfig:
    pop_size: int = 10
    n_generations: int = 4   # além da população inicial: 5 populações no total
    cxpb: float = 0.7       # prob. de cruzar cada par de pais
    mutpb: float = 0.3      # prob. de mutar cada filho
    indpb: float = 0.4      # prob. de mutar cada gene de um filho mutado
    sigma: float = 0.15     # desvio da mutação gaussiana (no intervalo [0, 1])
    tournsize: int = 3
    n_elite: int = 1        # melhores que passam intactos para a geração seguinte
    blend_alpha: float = 0.3

    def __post_init__(self) -> None:
        if self.pop_size < 2 or self.n_generations < 0:
            raise ValueError("pop_size >= 2 e n_generations >= 0")
        if not 0 <= self.n_elite < self.pop_size:
            raise ValueError("0 <= n_elite < pop_size")
        for nome in ("cxpb", "mutpb", "indpb"):
            if not 0.0 <= getattr(self, nome) <= 1.0:
                raise ValueError(f"{nome} deve estar em [0, 1]")


def _import_deap():
    try:
        from deap import base, creator, tools
    except ImportError as exc:  # pragma: no cover - mensagem de uso
        raise ImportError(
            "O Algoritmo Genético usa a biblioteca DEAP. Instale com `pip install deap`."
        ) from exc
    return base, creator, tools


def _clip01(values: Sequence[float]) -> list[float]:
    return [min(max(v, 0.0), 1.0) for v in values]


def run_genetic_search(
    x,
    y,
    folds,
    config: GAConfig = GAConfig(),
    *,
    space: Sequence[LogFloat | Choice] = SPACE,
    seed: int = DEFAULT_SEED,
    n_jobs: int | None = 1,
    evaluator=None,
) -> dict[str, Any]:
    """Sintoniza hiperparâmetros com um AG elitista (DEAP) e fitness = F1 macro em CV.

    * Indivíduo: lista de genes em [0, 1], um por hiperparâmetro (``decode``).
    * Seleção por torneio; cruzamento *blend* nos genes contínuos e troca de genes nos
      categóricos; mutação gaussiana (contínuos) / sorteio (categóricos); elitismo.
    * **Cache**: um candidato já avaliado não é reavaliado, e só os *candidatos novos* contam
      como avaliações de modelo (cada uma = 5 ajustes, um por fold).

    ``evaluator(candidatos, x, y, folds, seed=, n_jobs=)`` pode ser trocado nos testes.
    """
    base, creator, tools = _import_deap()
    evaluator = evaluator or evaluate_candidates

    if not hasattr(creator, "FitnessMaxF1"):
        creator.create("FitnessMaxF1", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "IndividualF1"):
        creator.create("IndividualF1", list, fitness=creator.FitnessMaxF1)

    random.seed(seed)  # o DEAP usa o módulo ``random`` global
    n_genes = len(space)
    cont = [i for i, g in enumerate(space) if g.continuous]
    cat = [i for i, g in enumerate(space) if not g.continuous]

    toolbox = base.Toolbox()
    toolbox.register("select", tools.selTournament, tournsize=config.tournsize)

    def crossover(a, b) -> None:
        if cont:  # blend nos contínuos
            ca, cb = [a[i] for i in cont], [b[i] for i in cont]
            tools.cxBlend(ca, cb, config.blend_alpha)
            for pos, i in enumerate(cont):
                a[i], b[i] = _clip01([ca[pos]])[0], _clip01([cb[pos]])[0]
        for i in cat:  # troca uniforme nos categóricos
            if random.random() < 0.5:
                a[i], b[i] = b[i], a[i]

    def mutate(ind) -> None:
        if cont:
            sub = [ind[i] for i in cont]
            tools.mutGaussian(sub, 0.0, config.sigma, config.indpb)
            for pos, i in enumerate(cont):
                ind[i] = _clip01([sub[pos]])[0]
        for i in cat:
            if random.random() < config.indpb:
                ind[i] = random.random()

    cache: dict[tuple, tuple[float, float]] = {}
    avaliados: list[dict[str, Any]] = []  # um registro por candidato novo, em ordem
    t0 = time.perf_counter()

    def evaluate(individuos) -> int:
        """Atribui fitness aos indivíduos; devolve quantos candidatos NOVOS foram avaliados."""
        decodificados = [decode(ind, space) for ind in individuos]
        novos: dict[tuple, dict[str, Any]] = {}
        for p in decodificados:
            k = params_key(p)
            if k not in cache and k not in novos:
                novos[k] = p
        resultados = evaluator(list(novos.values()), x, y, folds, seed=seed, n_jobs=n_jobs)
        for (k, p), (media, desvio) in zip(novos.items(), resultados):
            cache[k] = (media, desvio)
            avaliados.append({"params": p, "cv_f1_macro_mean": media, "cv_f1_macro_std": desvio,
                              "order": len(avaliados) + 1})
        for ind, p in zip(individuos, decodificados):
            ind.fitness.values = (cache[params_key(p)][0],)
        return len(novos)

    def novo_individuo():
        return creator.IndividualF1([random.random() for _ in range(n_genes)])

    populacao = [novo_individuo() for _ in range(config.pop_size)]
    hof = tools.HallOfFame(1)
    historico: list[dict[str, Any]] = []

    def registrar(geracao: int, novos: int) -> None:
        fits = [ind.fitness.values[0] for ind in populacao]
        hof.update(populacao)
        historico.append({
            "generation": geracao,
            "best_cv_f1_macro": float(max(fits)),
            "mean_cv_f1_macro": float(np.mean(fits)),
            "new_evaluations": int(novos),
            "cumulative_evaluations": len(cache),
            "elapsed_seconds": round(time.perf_counter() - t0, 3),
        })

    registrar(0, evaluate(populacao))
    for geracao in range(1, config.n_generations + 1):
        elite = [toolbox.clone(i) for i in tools.selBest(populacao, config.n_elite)]
        filhos = [toolbox.clone(i) for i in toolbox.select(populacao, config.pop_size - config.n_elite)]
        for i in range(0, len(filhos) - 1, 2):
            if random.random() < config.cxpb:
                crossover(filhos[i], filhos[i + 1])
        for ind in filhos:
            if random.random() < config.mutpb:
                mutate(ind)
        # Todo filho é (re)avaliado; o cache evita refazer os candidatos já vistos.
        populacao = elite + filhos
        registrar(geracao, evaluate(populacao))

    melhor = hof[0]
    best_params = decode(melhor, space)
    media, desvio = cache[params_key(best_params)]
    return {
        "best_params": best_params,
        "cv_f1_macro": {"mean": media, "std": desvio},
        "n_model_evaluations": len(cache),
        "n_cv_fits": len(cache) * len(folds),
        "n_evaluations_without_cache": config.pop_size * (config.n_generations + 1),
        "search_seconds": time.perf_counter() - t0,
        "config": asdict(config),
        "history": historico,
        "evaluated": avaliados,
    }


# --- GridSearchCV / RandomizedSearchCV (sklearn) -----------------------------
def run_sklearn_search(
    kind: str, x, y, folds, *, seed: int, n_jobs: int | None, n_iter: int | None = None
) -> dict[str, Any]:
    """``GridSearchCV`` (``kind="grid"``) ou ``RandomizedSearchCV`` (``"random"``) nos mesmos folds."""
    est = LINEAR_SVC_SPEC.build_estimator(seed)
    if kind == METHOD_GRID:
        search = GridSearchCV(est, dict(GRID), scoring=SCORING, cv=folds, n_jobs=n_jobs, refit=True)
    elif kind == METHOD_RANDOM:
        if not n_iter or n_iter < 1:
            raise ValueError("n_iter >= 1 é obrigatório no RandomizedSearchCV")
        search = RandomizedSearchCV(
            est, random_distributions(), n_iter=int(n_iter), scoring=SCORING, cv=folds,
            random_state=seed, n_jobs=n_jobs, refit=True,
        )
    else:
        raise ValueError(f"kind inválido: {kind!r}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        t0 = time.perf_counter()
        search.fit(x, y)
        total = time.perf_counter() - t0
    idx = int(search.best_index_)
    n_cand = len(search.cv_results_["params"])
    return {
        "best_params": {k: (v.item() if hasattr(v, "item") else v) for k, v in search.best_params_.items()},
        "cv_f1_macro": {
            "mean": float(search.best_score_),
            "std": float(search.cv_results_["std_test_score"][idx]),
        },
        "n_model_evaluations": int(n_cand),
        "n_cv_fits": int(n_cand * len(folds)),
        "search_seconds": float(total - search.refit_time_),
        "refit_seconds": float(search.refit_time_),
        "estimator": search.best_estimator_,
    }


# --- teste oficial -----------------------------------------------------------
def refit_and_test(best_params: Mapping[str, Any], data: TfidfData, seed: int, estimator=None):
    """Reajusta ``best_params`` no treino completo (se ``estimator`` não vier pronto) e avalia no teste."""
    refit_s = 0.0
    if estimator is None:
        estimator = LINEAR_SVC_SPEC.build_estimator(seed)
        estimator.set_params(**dict(best_params))
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            estimator.fit(data.x_train, data.y_train)
        refit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    pred = estimator.predict(data.x_test)
    todas = compute_all_metrics(data.y_test, pred)
    todas["auc_scores"] = compute_fold_metrics(
        data.y_test, pred, diagnostic_scores(estimator, data.x_test)
    )["auc_scores"]
    eval_s = time.perf_counter() - t1
    return {k: float(todas[k]) for k in TEST_KEYS}, refit_s, eval_s


# --- orquestração ------------------------------------------------------------
def _method_entry(label: str, search: Mapping[str, Any], data: TfidfData, seed: int, **extra) -> dict:
    refit_s = float(search.get("refit_seconds", 0.0))
    test, refit_extra, eval_s = refit_and_test(
        search["best_params"], data, seed, estimator=search.get("estimator")
    )
    refit_s += refit_extra
    entry = {
        "label": label,
        "best_params": dict(search["best_params"]),
        "cv_f1_macro": dict(search["cv_f1_macro"]),
        "test_metrics": test,
        "n_model_evaluations": int(search["n_model_evaluations"]),
        "n_cv_fits": int(search["n_cv_fits"]),
        "timing_seconds": {
            "search": round(float(search["search_seconds"]), 3),
            "refit": round(refit_s, 3),
            "evaluation": round(eval_s, 3),
            "total_search_and_refit": round(float(search["search_seconds"]) + refit_s, 3),
        },
    }
    entry.update(extra)
    return entry


def load_task16_reference(path: str | Path | None) -> dict[str, Any] | None:
    """Referência da TAREFA 16 (``svm_tfidf.json``: RandomizedSearchCV exaustivo em 7 valores de C)."""
    if path is None or not Path(path).is_file():
        return None
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {
        "source": str(Path(path).name),
        "search": d.get("protocol", {}).get("search"),
        "param_grid": d.get("param_grid"),
        "best_params": d.get("best_params"),
        "n_model_evaluations": d.get("protocol", {}).get("n_candidates_evaluated"),
        "cv_f1_macro": d.get("cv_f1_macro"),
        "test_metrics": {k: d.get("test_metrics", {}).get(k) for k in ("f1_macro", "accuracy", "mae", "rmse", "auc")}
        | {"accuracy_adjacent": d.get("classification", {}).get("accuracy_adjacent")},
        "timing_seconds": d.get("timing_seconds"),
        "note": "grid diferente (só C, penalty l2) e ambiente de execução possivelmente diferente; "
                "serve de referência, não de comparação de tempo.",
    }


def _delta(a: Mapping[str, float], b: Mapping[str, float]) -> dict[str, float]:
    return {k: float(a[k] - b[k]) for k in a if k in b and a[k] is not None and b[k] is not None}


def run_comparison(
    data: TfidfData,
    *,
    ga_config: GAConfig = GAConfig(),
    seed: int = DEFAULT_SEED,
    n_jobs: int | None = 1,
    run_random: bool = True,
    reference_json: str | Path | None = None,
) -> dict[str, Any]:
    """Roda grid, AG e (opcional) busca aleatória com o mesmo orçamento do AG; devolve o JSON."""
    contagens = np.bincount(data.y_train)
    contagens = contagens[contagens > 0]
    if contagens.min() < N_SPLITS:
        raise ValueError(f"há classe com {int(contagens.min())} exemplos no treino, menos que {N_SPLITS} folds")

    folds = make_folds(data.y_train, data.x_train)
    metodos: dict[str, dict] = {}

    grid = run_sklearn_search(METHOD_GRID, data.x_train, data.y_train, folds, seed=seed, n_jobs=n_jobs)
    metodos[METHOD_GRID] = _method_entry(METHOD_LABELS[METHOD_GRID], grid, data, seed,
                                         search_space={"grid": GRID, "grid_size": grid_size()})

    ga = run_genetic_search(data.x_train, data.y_train, folds, ga_config, seed=seed, n_jobs=n_jobs)
    metodos[METHOD_GENETIC] = _method_entry(
        METHOD_LABELS[METHOD_GENETIC], ga, data, seed,
        ga_config=ga["config"], history=ga["history"],
        n_evaluations_without_cache=ga["n_evaluations_without_cache"],
    )

    if run_random:
        rnd = run_sklearn_search(METHOD_RANDOM, data.x_train, data.y_train, folds, seed=seed,
                                 n_jobs=n_jobs, n_iter=ga["n_model_evaluations"])
        metodos[METHOD_RANDOM] = _method_entry(METHOD_LABELS[METHOD_RANDOM], rnd, data, seed,
                                               n_iter=ga["n_model_evaluations"])

    g, a = metodos[METHOD_GRID], metodos[METHOD_GENETIC]
    t_g, t_a = g["timing_seconds"]["search"], a["timing_seconds"]["search"]
    comparacao = {
        "genetic_minus_grid": {
            "cv_f1_macro": a["cv_f1_macro"]["mean"] - g["cv_f1_macro"]["mean"],
            **{f"test_{k}": v for k, v in _delta(a["test_metrics"], g["test_metrics"]).items()},
        },
        "evaluation_ratio_genetic_over_grid": a["n_model_evaluations"] / g["n_model_evaluations"],
        "search_time_ratio_genetic_over_grid": (t_a / t_g) if t_g > 0 else None,
        "reading": "AG menos grid. Em f1/accuracy/accuracy_adjacent/auc, valor negativo = AG pior; "
                   "em mae/rmse/manhattan/euclidean, valor negativo = AG melhor. Razão < 1 = AG mais barato.",
    }
    return {
        "task": "ga_vs_gridsearch_tfidf",
        "model": "linear_svc",
        "features": "tfidf",
        "protocol": {
            "cv": f"StratifiedKFold(n_splits={N_SPLITS}, shuffle=True, random_state={CV_SEED})",
            "cv_stratified_by": "rating (label 0..4), somente no treino",
            "folds": "os mesmos folds para grid, AG e busca aleatória",
            "scoring": SCORING,
            "refit": "melhor modelo de cada método reajustado no treino completo",
            "evaluation": "teste oficial (tfidf_test.npz), uma única vez por método",
            "seed": seed,
            "n_jobs": n_jobs,
            "evaluation_unit": "1 avaliação de modelo = 1 candidato nos 5 folds (5 ajustes)",
        },
        "data": {
            "n_train": int(data.x_train.shape[0]),
            "n_test": int(data.x_test.shape[0]),
            "n_features": data.n_features,
            "sample_n": data.sample_n,
        },
        "search_space": {
            "genes": [
                {"name": g_.name, "type": "log-float", "low": g_.low, "high": g_.high}
                if g_.continuous else {"name": g_.name, "type": "choice", "options": list(g_.options)}
                for g_ in SPACE
            ],
            "grid": GRID,
            "grid_size": grid_size(),
        },
        "methods": metodos,
        "reference_task16": load_task16_reference(reference_json),
        "comparison": comparacao,
        "sklearn_version": sklearn.__version__,
        "deap_version": _deap_version(),
    }


def _deap_version() -> str | None:
    try:
        import deap

        return getattr(deap, "__version__", None)
    except ImportError:  # pragma: no cover
        return None


# --- saída -------------------------------------------------------------------
def _json_default(o: Any):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(f"não serializável: {type(o)}")


def save_comparison(result: Mapping[str, Any], output_dir: str | Path) -> dict[str, Path]:
    """Grava JSON, CSV de comparação e CSV do histórico do AG (sem as figuras)."""
    import csv

    out = Path(output_dir) / "metrics"
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": out / "ga_vs_gridsearch_tfidf.json",
        "csv": out / "ga_vs_gridsearch_tfidf.csv",
        "history": out / "ga_history_tfidf.csv",
    }
    paths["json"].write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=_json_default) + "\n", encoding="utf-8"
    )

    campos = ["method", "n_model_evaluations", "n_cv_fits", "search_seconds", "total_seconds",
              "cv_f1_macro_mean", "cv_f1_macro_std", "test_f1_macro", "test_accuracy",
              "test_accuracy_adjacent", "best_params"]
    with paths["csv"].open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        for nome, m in result["methods"].items():
            t = m["timing_seconds"]
            w.writerow({
                "method": m["label"], "n_model_evaluations": m["n_model_evaluations"],
                "n_cv_fits": m["n_cv_fits"], "search_seconds": t["search"],
                "total_seconds": t["total_search_and_refit"],
                "cv_f1_macro_mean": m["cv_f1_macro"]["mean"], "cv_f1_macro_std": m["cv_f1_macro"]["std"],
                "test_f1_macro": m["test_metrics"]["f1_macro"], "test_accuracy": m["test_metrics"]["accuracy"],
                "test_accuracy_adjacent": m["test_metrics"]["accuracy_adjacent"],
                "best_params": json.dumps(m["best_params"], ensure_ascii=False),
            })
    ref = result.get("reference_task16")
    if ref:  # linha de referência da TAREFA 16 (outro grid; tempo de outro ambiente)
        t = ref.get("timing_seconds") or {}
        with paths["csv"].open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=campos)
            w.writerow({
                "method": "Referência TAREFA 16 (RandomizedSearchCV, só C)",
                "n_model_evaluations": ref.get("n_model_evaluations"),
                "n_cv_fits": (ref.get("n_model_evaluations") or 0) * N_SPLITS,
                "search_seconds": "", "total_seconds": t.get("search_and_refit", ""),
                "cv_f1_macro_mean": (ref.get("cv_f1_macro") or {}).get("mean"),
                "cv_f1_macro_std": (ref.get("cv_f1_macro") or {}).get("std"),
                "test_f1_macro": ref["test_metrics"].get("f1_macro"),
                "test_accuracy": ref["test_metrics"].get("accuracy"),
                "test_accuracy_adjacent": ref["test_metrics"].get("accuracy_adjacent"),
                "best_params": json.dumps(ref.get("best_params"), ensure_ascii=False),
            })
    hist = result["methods"][METHOD_GENETIC]["history"]
    with paths["history"].open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)
    return paths
