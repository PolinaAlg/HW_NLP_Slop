from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def rate_draws(part, label, rng, n_boot=1000):
    g = part.loc[part.label == label].groupby("group_id").pred.agg(["sum", "count"])
    pick = rng.integers(0, len(g), size=(n_boot, len(g)))
    positive = g["sum"].to_numpy()[pick].sum(axis=1)
    count = g["count"].to_numpy()[pick].sum(axis=1)
    return rng.beta(positive + 0.5, count - positive + 0.5)


def share_draws(part, rng, n_boot=1000):
    g = part.groupby("block").pred.agg(["sum", "count"])
    if len(g) == 1:
        return rng.beta(part.pred.sum() + 0.5, len(part) - part.pred.sum() + 0.5, n_boot)
    pick = rng.integers(0, len(g), size=(n_boot, len(g)))
    return g["sum"].to_numpy()[pick].sum(axis=1) / g["count"].to_numpy()[pick].sum(axis=1)


def main():
    cc = pd.read_parquet(ROOT / "data/cc_sample.parquet")
    public = pd.read_parquet(ROOT / "data/public.parquet")
    training_urls = set(public.url) | set(pd.read_parquet(ROOT / "data/human_sources.parquet").url)
    cc = cc.loc[~cc.url.isin(training_urls) & ~cc.text.isin(set(public.text))].copy()
    p = ROOT / "results/cc_encoder_predictions.parquet"
    model = ROOT / "models/dev.pt"
    if model.exists():
        from src.encoder import predict_encoder

        scores, info = predict_encoder(cc.text.tolist(), model)
        cc["score"] = scores
        cc["pred"] = (scores >= info["threshold"]).astype(int)
        cc[["id", "score", "pred"]].to_parquet(p, index=False)
    else:
        cached = pd.read_parquet(p)
        if list(cached.id) != list(cc.id):
            raise ValueError("Изменились документы Common Crawl")
        cc["score"] = cached.score.to_numpy()
        cc["pred"] = cached.pred.to_numpy()
    preds = pd.read_csv(ROOT / "results/encoder_public_oof_predictions.csv", dtype={"id": str})
    calib = public.loc[public.fold == 0].merge(preds, on="id", validate="one_to_one")
    rng = np.random.default_rng(42)
    draws = {}
    rates = []
    for lang in ["en", "ru"]:
        d = calib.loc[calib.lang == lang]
        fpr = d.loc[d.label == 0, "pred"].mean()
        tpr = d.loc[d.label == 1, "pred"].mean()
        draws[lang] = (rate_draws(d, 0, rng), rate_draws(d, 1, rng), fpr, tpr)
        rates.append(
            dict(lang=lang, n_human=int(d.label.eq(0).sum()), n_ai=int(d.label.eq(1).sum()), fpr=fpr, tpr=tpr)
        )
    pd.DataFrame(rates).to_csv(ROOT / "results/cc_calibration.csv", index=False)
    top = list(
        dict.fromkeys(
            domain
            for lang in ["en", "ru"]
            for domain in cc.loc[cc.lang.eq(lang), "domain"].value_counts().head(10).index
        )
    )
    parts = [(year, lang, "ALL", part) for (year, lang), part in cc.groupby(["year", "lang"])]
    parts += [
        (year, lang, domain, part)
        for (year, lang, domain), part in cc.loc[cc.domain.isin(top)].groupby(["year", "lang", "domain"])
    ]
    rows = []
    diagnostics = []
    for year, lang, domain, d in parts:
        fp, tp, fpr, tpr = draws[lang]
        q = float(d.pred.mean())
        den = tpr - fpr
        raw = (q - fpr) / den if den > 0 else np.nan
        qb = share_draws(d, rng)
        valid = (tp - fp) > 0.02
        corrected = np.clip((qb[valid] - fp[valid]) / (tp[valid] - fp[valid]), 0, 1)
        lo, hi = np.quantile(corrected, [0.025, 0.975]) if len(corrected) else [np.nan, np.nan]
        point = float(np.clip(raw, 0, 1)) if np.isfinite(raw) else np.nan
        lo = min(float(lo), point)
        hi = max(float(hi), point)
        rows.append(
            dict(
                year=int(year),
                lang=lang,
                domain=domain,
                n_docs=len(d),
                raw_share=q,
                corrected_share=point,
                ci_low=lo,
                ci_high=hi,
            )
        )
        diagnostics.append(
            dict(
                year=int(year),
                lang=lang,
                domain=domain,
                n_blocks=int(d.block.nunique()),
                corrected_before_clipping=raw,
                valid_draw_fraction=float(valid.mean()),
            )
        )
    out = pd.DataFrame(rows).sort_values(["domain", "lang", "year"])
    out.to_csv(ROOT / "cc_share.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(ROOT / "results/cc_share_diagnostics.csv", index=False)
    controls = (
        cc.loc[cc.year.lt(2022) & cc.pred.eq(1)]
        .sort_values("score", ascending=False)
        .groupby("lang", group_keys=False)
        .head(2)
    )
    examples = controls[["id", "year", "lang", "domain", "text", "score"]].copy()
    examples["text"] = examples.text.str[:2500]
    (ROOT / "results/cc_pre2022_examples.json").write_text(
        examples.to_json(orient="records", force_ascii=False, indent=2), encoding="utf-8"
    )
    print(out.loc[out.domain == "ALL"].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
