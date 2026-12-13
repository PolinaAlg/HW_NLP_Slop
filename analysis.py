import json
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import core, evaluate
from src.transfer import transfer_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
DATA = ROOT / "data"
METHODS = ["tfidf", "embedding", "features", "judge", "ensemble", "encoder"]


def comparison(public, paired):
    public["len_bin"] = pd.cut(public.length, [0, 500, 1000, 2000, 4000, 8000, np.inf], right=False).astype(
        str
    )
    public["format"] = public.text.str.contains(r"(?m)^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s)", regex=True)
    public["url_in_text"] = public.text.str.contains(r"https?://", regex=True)
    selected = []
    for _, part in public.groupby(["lang", "len_bin", "format", "url_in_text"], observed=True):
        n = int(part.label.value_counts().min()) if part.label.nunique() == 2 else 0
        for label in [0, 1]:
            if n:
                selected.extend(part.loc[part.label == label].sample(n=n, random_state=42).id)
    matched = public.loc[public.id.isin(selected)].copy()
    summary = []
    summary_matched = []
    for k in METHODS:
        pred = pd.read_csv(
            OUT / f"{k}_public_oof_predictions.csv", dtype={"id": str}, float_precision="round_trip"
        )
        m = evaluate(public, pred, seed=42)
        (OUT / f"{k}_public_oof_metrics.json").write_text(json.dumps(m, indent=2))
        summary.append({"method": k, **{n: m[n] for n in ["pr_auc", "roc_auc", "tpr_at_fpr_1pct", "f1"]}})
        match = evaluate(matched, pred, n_boot=0)
        summary_matched.append(
            {"method": k, **{n: v for n, v in match.items() if isinstance(v, (int, float))}}
        )
    pd.DataFrame(summary).to_csv(OUT / "public_oof_summary.csv", index=False)
    pd.DataFrame(summary_matched).to_csv(OUT / "confound_matched_summary.csv", index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))
    stats = []
    for source, part in [("public", public), ("paired", paired)]:
        for (label, lang), g in part.groupby(["label", "lang"]):
            stats.append(
                dict(
                    source=source,
                    label=label,
                    lang=lang,
                    n=len(g),
                    median_chars=float(g.length.median()),
                    median_words=float(g.text.str.split().str.len().median()),
                    markdown_share=float(
                        g.text.str.contains(r"(?m)^\s*(?:#{1,6}\s|[-*+]\s|\d+[.)]\s)").mean()
                    ),
                )
            )
    pd.DataFrame(stats).to_csv(ROOT / "results/confound_statistics.csv", index=False)

    own = paired.loc[paired.fold == 0]
    mode_rows = []
    predictions = pd.read_csv(OUT / "paired_predictions.csv", dtype={"id": str})
    for kind, pred in predictions.groupby("method", sort=False):
        joined = own.merge(pred, on="id", validate="one_to_one")
        for col in ["mode", "source"]:
            for name, g in joined.groupby(col):
                if g.label.nunique() < 2:
                    continue
                mode_rows.append(
                    {
                        "method": kind,
                        "slice_type": col,
                        "slice": name,
                        "n": len(g),
                        **core(g.label.to_numpy(), g.score.to_numpy(), g.pred.to_numpy()),
                    }
                )
    pd.DataFrame(mode_rows).to_csv(ROOT / "results/paired_slices.csv", index=False)


def robustness():
    df = pd.read_parquet(DATA / "robustness.parquet")
    for condition in ["paraphrase", "free_edit", "light_edit"]:
        edits = df.loc[df.condition == condition]
        fractions = [
            1 - SequenceMatcher(None, r.original_text.split(), r.text.split(), autojunk=False).ratio()
            for r in edits.itertuples()
        ]
        print(condition, len(edits), "медиана изменений", np.median(fractions))
        if condition == "light_edit":
            compliant = set(edits.loc[np.array(fractions) <= 0.05, "id"])
    scores = pd.read_csv(OUT / "robustness_predictions.csv", dtype={"id": str})
    rows = []
    genre = []
    for k, out in scores.groupby("method", sort=False):
        joined = df.merge(out, on="id", validate="one_to_one")
        for cond, g in joined.groupby("condition"):
            rows.append({"method": k, "condition": cond, "n": len(g), "ai_decision_rate": g.pred.mean()})
        g = joined.loc[joined.id.isin(compliant)]
        if len(g):
            rows.append(
                {
                    "method": k,
                    "condition": "light_edit_changes_at_most_5pct",
                    "n": len(g),
                    "ai_decision_rate": g.pred.mean(),
                }
            )
        for name, g in df.loc[df.condition.isin(["ood_original", "ood_rewrite"])].groupby("genre"):
            m = evaluate(g, out, n_boot=0)
            genre.append(
                {"method": k, "genre": name, **{a: b for a, b in m.items() if isinstance(b, (int, float))}}
            )
    pd.DataFrame(rows).to_csv(OUT / "attack_decision_rates.csv", index=False)
    pd.DataFrame(genre).to_csv(OUT / "ood_metrics.csv", index=False)


def errors(public):
    p = pd.read_csv(OUT / "encoder_public_oof_predictions.csv", dtype={"id": str})
    errors = public.loc[public.fold == 0].merge(p, on="id", validate="one_to_one")
    examples = []
    for name, m in [
        ("false_positive", (errors.label == 0) & (errors.pred == 1)),
        ("false_negative", (errors.label == 1) & (errors.pred == 0)),
    ]:
        g = (
            errors.loc[m]
            .sort_values("score", ascending=name == "false_negative")
            .groupby("lang", group_keys=False)
            .head(3)
        )
        for r in g.to_dict("records"):
            r["error_type"] = name
            examples.append(r)
    (ROOT / "results/error_examples.json").write_text(
        json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    public = pd.read_parquet(DATA / "public.parquet")
    paired = pd.read_parquet(DATA / "paired_corpus.parquet")
    comparison(public.copy(), paired)
    errors(public)
    robustness()
    transfer_score(public)
