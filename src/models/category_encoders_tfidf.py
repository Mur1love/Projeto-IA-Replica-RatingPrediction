
def _fit_encode(name: str, cat_train: np.ndarray, y_train: np.ndarray,
                cat_valid: np.ndarray | None = None):
    """Retorna matriz treino (cross-fit para TargetEncoder) e validação/teste."""
    if name == "tfidf":
        return None, None
    enc = _encoder(name)
    train_2d = cat_train.reshape(-1, 1)
    if name == "target":
        # fit_transform realiza cross-fitting dentro do fold; evita memorizar
        # a própria observação ao produzir as features do treino.
        z_train = enc.fit_transform(train_2d, y_train)
    else:
        z_train = enc.fit_transform(train_2d, y_train)
    if name == "ordinal":
        # Codifica primeiro (incluindo categorias inéditas como -1) e só então
        # padroniza com estatísticas do treino do fold.
        z_valid = enc.transform(cat_valid.reshape(-1, 1)) if cat_valid is not None else None
        scaler = StandardScaler()
        z_train = scaler.fit_transform(z_train)
        z_valid = scaler.transform(z_valid) if z_valid is not None else None
    else:
        z_valid = enc.transform(cat_valid.reshape(-1, 1)) if cat_valid is not None else None
    return sp.csr_matrix(z_train), (sp.csr_matrix(z_valid) if z_valid is not None else None)


def _augment(x: sp.csr_matrix, encoded: sp.csr_matrix | None) -> sp.csr_matrix:
    return x if encoded is None else sp.hstack([x, encoded], format="csr")


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "Acc±1": float(np.mean(np.abs(y_true - y_pred) <= 1)),
    }


def evaluate_encoder(name: str, x_train: sp.csr_matrix, y_train: np.ndarray,
                     cat_train: np.ndarray, x_test: sp.csr_matrix,
                     y_test: np.ndarray, cat_test: np.ndarray, *, seed: int = 42) -> dict[str, Any]:
    """Busca C por F1 macro em CV, refit e mede uma vez no teste oficial."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_scores: dict[float, list[float]] = {float(c): [] for c in LINEAR_SVC_GRID["C"]}
    start = time.perf_counter()
    for train_idx, valid_idx in cv.split(x_train, y_train):
        z_tr, z_va = _fit_encode(name, cat_train[train_idx], y_train[train_idx], cat_train[valid_idx])
        x_tr = _augment(x_train[train_idx], z_tr)
        x_va = _augment(x_train[valid_idx], z_va)
        for c in fold_scores:
            model = LinearSVC(C=c, penalty="l2", random_state=seed, max_iter=10000)
            model.fit(x_tr, y_train[train_idx])
            pred = model.predict(x_va)
            fold_scores[c].append(float(f1_score(y_train[valid_idx], pred,
                                                  average="macro", zero_division=0)))
    best_c = max(fold_scores, key=lambda c: (np.mean(fold_scores[c]), -c))

    z_train, z_test = _fit_encode(name, cat_train, y_train, cat_test)
    xtr = _augment(x_train, z_train)
    xte = _augment(x_test, z_test)
    best = LinearSVC(C=best_c, penalty="l2", random_state=seed, max_iter=10000)
    best.fit(xtr, y_train)  # refit em todo o treino; TargetEncoder cross-fit no treino
    pred = best.predict(xte)
    elapsed = time.perf_counter() - start
    return {
        "encoder": name,
        "model": "LinearSVC",
        "best_params": {"C": best_c, "penalty": "l2"},
        "cv_f1_macro": {"mean": float(np.mean(fold_scores[best_c])),
                        "std": float(np.std(fold_scores[best_c], ddof=1))},
        "cv_candidates": {str(c): {"mean": float(np.mean(v)),
                                    "std": float(np.std(v, ddof=1))} for c, v in fold_scores.items()},
        "test_metrics": _metrics(y_test, pred),
        "data": {"n_train": int(len(y_train)), "n_test": int(len(y_test)),
                 "tfidf_features": int(x_train.shape[1]),
                 "total_features": int(xtr.shape[1])},
        "protocol": {"cv": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
                     "scoring": "f1_macro", "refit": "LinearSVC reajustado no treino completo",
                     "test": "holdout oficial; uma única avaliação",
                     "target_encoder": "fit_transform apenas no treino de cada fold; transform na validação/teste",
                     "ordinal_scaling": "StandardScaler ajustado apenas no treino de cada fold"},
        "elapsed_seconds": round(elapsed, 3), "sklearn_version": sklearn.__version__,
    }


def run_experiment(train_csv: str | Path, test_csv: str | Path,
                   processed_dir: str | Path, output_dir: str | Path) -> pd.DataFrame:
    data = load_tfidf_data(processed_dir)
    cat_train, cat_test = load_aligned_categories(train_csv, test_csv, processed_dir)
    if len(cat_train) != len(data.y_train) or len(cat_test) != len(data.y_test):
        raise ValueError("categorias e rótulos TF-IDF não estão alinhados")
    results = [evaluate_encoder(n, data.x_train, data.y_train, cat_train,
                                data.x_test, data.y_test, cat_test) for n in ENCODERS]
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "category_encoder_tfidf.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    rows = [{"encoder": r["encoder"], "cv_f1_macro": r["cv_f1_macro"]["mean"],
             **r["test_metrics"], "best_C": r["best_params"]["C"]} for r in results]
    table = pd.DataFrame(rows)
    table.to_csv(out / "category_encoder_tfidf.csv", index=False)
    return table


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", default="data/raw/train.csv")
    p.add_argument("--test", default="data/raw/test.csv")
    p.add_argument("--processed-dir", default="data/processed")
    p.add_argument("--output-dir", default="results/metrics")
    a = p.parse_args(argv)
    print(run_experiment(a.train, a.test, a.processed_dir, a.output_dir).to_string(index=False))


if __name__ == "__main__":
    main()
