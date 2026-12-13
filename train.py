import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import core, evaluate
from src.encoder import fit_encoder, predict_encoder, threshold
from src.features import BASIC_NAMES, CFG, features

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DATA = ROOT / "data"
MODELS = ROOT / "models"
GRID = {"tfidf": [{"C": 4}], "embedding": [{"C": 0.5}, {"C": 4}], "features": [{"depth": 4}, {"depth": 6}]}
WEIGHTS = {"features": 0.5, "tfidf": 0.25, "embedding": 0.25}


def fit_candidate(kind, params, values, y, seed=42):
    if kind == "tfidf":
        model = make_pipeline(
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 4),
                max_features=300000,
                sublinear_tf=True,
                min_df=3,
                dtype=np.float32,
            ),
            LogisticRegression(C=params["C"], max_iter=2000, class_weight="balanced", random_state=seed),
        )
    elif kind == "embedding":
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=params["C"], max_iter=1500, class_weight="balanced", random_state=seed),
        )
    else:
        model = CatBoostClassifier(
            iterations=600,
            depth=params["depth"],
            learning_rate=0.04,
            l2_leaf_reg=5,
            auto_class_weights="Balanced",
            random_seed=seed,
            thread_count=6,
            verbose=False,
            allow_writing_files=False,
        )
    return model.fit(values, y)


def inputs(df, robust=False):
    x = features(df, robust)
    x["features"] = np.column_stack([x["basic"], x["lm"]])
    x["tfidf"] = df.text.str[: CFG["max_chars"]].to_numpy()
    return x


def fit(df, x, train, val, path, main_split):
    y = df.label.to_numpy()
    models = {}
    scores = {}
    candidates = []
    for name, grid in GRID.items():
        best = -1
        for params in grid:
            model = fit_candidate(name, params, x[name][train], y[train])
            s = model.predict_proba(x[name][val])[:, 1]
            ap = average_precision_score(y[val], s)
            candidates.append({"method": name, "params": json.dumps(params), "pr_auc": ap})
            if ap > best:
                best = ap
                models[name] = model
                scores[name] = s
    scores["judge"] = x["judge"][val]
    scores["ensemble"] = sum(w * scores[k] for k, w in WEIGHTS.items())
    scores["encoder"], _, history = fit_encoder(
        df.loc[train, "text"].tolist(), y[train], df.loc[val, "text"].tolist(), y[val], path
    )
    cuts = {k: threshold(y[val], s) for k, s in scores.items()}
    if main_split:
        pd.DataFrame(candidates).to_csv(OUT / "val_candidates.csv", index=False)
        (OUT / "encoder_training_history.json").write_text(json.dumps(history, indent=2))
        rows = []
        for k, s in scores.items():
            out = predictions(df.loc[val], s, cuts[k])
            rows.append({"method": k, "threshold": cuts[k], **metrics(df.loc[val], out)})
        table = pd.DataFrame(rows)
        table.to_csv(OUT / "val_summary.csv", index=False)
        print(table[["method", "pr_auc", "f1"]])
    return models, cuts


def predictions(df, s, cut):
    return pd.DataFrame({"id": df.id.to_numpy(), "score": s, "pred": (s >= cut).astype(int)})


def metrics(labels, pred):
    m = evaluate(labels, pred, n_boot=0)
    return {k: v for k, v in m.items() if isinstance(v, (int, float))}


def predict(df, x, mask, models, cuts, path):
    part = df.loc[mask]
    scores = {k: model.predict_proba(x[k][mask])[:, 1] for k, model in models.items()}
    scores["judge"] = x["judge"][mask]
    scores["ensemble"] = sum(w * scores[k] for k, w in WEIGHTS.items())
    scores["encoder"], _ = predict_encoder(part.text.tolist(), path)
    return {k: predictions(part, s, cuts[k]) for k, s in scores.items()}


def ablations(df, x, train, val, test, model):
    cols = [0, 1, 7, 10, 11, 19, 20, 21]
    depth = model.get_params()["depth"]
    y = df.label.to_numpy()
    variants = {
        "confound_only": x["basic"][:, cols],
        "features_no_lm": x["basic"],
        "features_no_confound": np.delete(x["features"], cols, axis=1),
    }
    for name, values in variants.items():
        if name == "confound_only":
            clf = make_pipeline(
                StandardScaler(), LogisticRegression(C=1, class_weight="balanced", max_iter=1000)
            )
            clf.fit(values[train], y[train])
        else:
            clf = fit_candidate("features", {"depth": depth}, values[train], y[train])
        cut = threshold(y[val], clf.predict_proba(values[val])[:, 1])
        out = predictions(df.loc[test], clf.predict_proba(values[test])[:, 1], cut)
        m = evaluate(df.loc[test], out, n_boot=300, seed=42)
        (OUT / f"{name}_test_metrics.json").write_text(json.dumps(m, indent=2))
    names = BASIC_NAMES + ["lm_mean_nll", "lm_std_nll", "lm_q90_nll", "lm_low_nll_fraction"]
    importance = pd.DataFrame({"feature": names, "importance": model.feature_importances_})
    importance.sort_values("importance", ascending=False).to_csv(OUT / "feature_importance.csv", index=False)


def compare(df, public, unique):
    x = inputs(df)
    pub = df.id.isin(public.id).to_numpy()
    parts = []
    rows = []
    for fold in range(5):
        print("Fold", fold)
        val_fold = (fold + 1) % 5
        train = ~df.fold.isin([fold, val_fold]).to_numpy() & unique
        val = df.fold.eq(val_fold).to_numpy() & pub
        test = df.fold.eq(fold).to_numpy() & pub
        path = MODELS / ("dev.pt" if fold == 0 else "split.pt")
        models, cuts = fit(df, x, train, val, path, fold == 0)
        preds = predict(df, x, test, models, cuts, path)
        for k, out in preds.items():
            rows.append({"method": k, "fold": fold, "threshold": cuts[k], **metrics(df.loc[test], out)})
        parts.append(preds)
        if fold == 0:
            ablations(df, x, train, val, test, models["features"])
            own = df.fold.eq(0).to_numpy() & ~pub
            pairs = predict(df, x, own, models, cuts, path)
            pd.concat([p.assign(method=k) for k, p in pairs.items()]).to_csv(
                OUT / "paired_predictions.csv", index=False
            )
            other = pd.read_parquet(DATA / "robustness.parquet")
            ood = predict(other, inputs(other, True), np.ones(len(other), bool), models, cuts, path)
            pd.concat([p.assign(method=k) for k, p in ood.items()]).to_csv(
                OUT / "robustness_predictions.csv", index=False
            )

    pd.DataFrame(rows).to_csv(OUT / "folds_summary.csv", index=False)
    for k in parts[0]:
        pd.concat([fold[k] for fold in parts]).to_csv(OUT / f"{k}_public_oof_predictions.csv", index=False)
    rows = []
    for generator in sorted(df.loc[df.label == 1, "generator"].unique()):
        print("Без", generator)
        keep = df.generator.ne(generator)
        train = (df.fold.ge(2) & keep).to_numpy() & unique
        val = (df.fold.eq(1) & keep).to_numpy() & pub
        langs = df.loc[~keep, "lang"].unique()
        test = (df.fold.eq(0) & df.lang.isin(langs) & (df.label.eq(0) | ~keep)).to_numpy()
        y = df.loc[test, "label"].to_numpy()
        if len(np.unique(y)) < 2:
            continue
        path = MODELS / "split.pt"
        models, cuts = fit(df, x, train, val, path, False)
        for k, p in predict(df, x, test, models, cuts, path).items():
            rows.append(
                {
                    "method": k,
                    "heldout_generator": generator,
                    "n": len(y),
                    "n_ai": int(y.sum()),
                    "threshold": cuts[k],
                    **core(y, p.score.to_numpy(), p.pred.to_numpy()),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "leave_one_generator_out.csv", index=False)


def final(df, public):
    p = pd.read_csv(OUT / "encoder_public_oof_predictions.csv", dtype={"id": str})
    joined = public[["id", "label"]].merge(p, on="id", validate="one_to_one")
    cut = threshold(joined.label, joined.score)
    history = pd.read_json(OUT / "encoder_training_history.json")
    epochs = int(history.loc[history.val_ap.idxmax(), "epoch"])
    fit_encoder(
        df.text.tolist(),
        df.label.to_numpy(),
        None,
        None,
        MODELS / "encoder_final.pt",
        epochs=epochs,
        final_threshold=cut,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    public = pd.read_parquet(DATA / "public.parquet")
    pairs = pd.read_parquet(DATA / "paired_corpus.parquet")
    df = pd.concat([public, pairs], ignore_index=True)
    unique = ~df.text.str.casefold().str.split().str.join(" ").duplicated().to_numpy()
    if args.final:
        final(df.loc[unique], public)
    else:
        compare(df, public, unique)
