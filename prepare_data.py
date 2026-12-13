import gc
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.features import CFG, download, model_location
from src.sources import collect_cc, collect_ood

ROOT = Path(__file__).resolve().parent


def domain(url):
    host = (urlsplit(url).hostname or "").lower().removeprefix("www.")
    p = host.split(".")
    tail = ".".join(p[-2:])
    return (
        ".".join(p[-3:])
        if tail in {"co.uk", "org.uk", "com.au", "co.nz", "com.br", "co.jp", "com.cn"}
        else tail
    )


def plain(text):
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"(?m)^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+)", "", text)
    text = re.sub(r"[*_|]", " ", text.replace(chr(96), " "))
    return re.sub(r"\s+", " ", text).strip()


def add_external(sources, public):
    cc = pd.read_parquet(ROOT / "data/cc_sample.parquet")
    cc["source_domain"] = cc.url.map(domain)
    forbidden = set(public.domain)
    rows = sources.to_dict("records")
    for lang in ["en", "ru"]:
        pool = cc.loc[
            cc.lang.eq(lang) & cc.year.between(2018, 2021) & ~cc.source_domain.isin(forbidden)
        ].sample(frac=1, random_state=42)
        used = set()
        count = 0
        for r in pool.itertuples():
            if r.source_domain in used:
                continue
            text = plain(r.text)
            words = text.split()
            if not 600 <= len(text) <= 7000 or len(set(w.lower() for w in words)) / len(words) < 0.3:
                continue
            mode = ["rewrite", "topic", "continue", "summary"][count % 4]
            target = min(220, max(70, int(len(words) * (0.65 if mode == "summary" else 1))))
            human = " ".join(words[:target])
            sid = "cc-source-" + hashlib.sha256(r.id.encode()).hexdigest()[:16]
            group = "external-" + r.source_domain
            fold = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 5
            rows.append(
                dict(
                    id="own-" + sid,
                    text=human,
                    label=0,
                    generator="human",
                    lang=lang,
                    length=len(human),
                    url=r.url,
                    domain=r.source_domain,
                    group_id=group,
                    fold=fold,
                    source_id=sid,
                    source_text=" ".join(words[:350]),
                    mode=mode,
                    target_words=target,
                    source="FineWeb_pre2022" if lang == "en" else "FineWeb2_pre2022",
                    crawl_date=r.date,
                    cc_id=r.id,
                )
            )
            used.add(r.source_domain)
            count += 1
            if count == 16:
                break
        if count != 16:
            raise ValueError("Too few eligible external sources")
    return pd.DataFrame(rows)


def prepare():
    df = pd.read_parquet(ROOT / "data/public.parquet")
    df["domain"] = df.url.map(domain)
    df["group_id"] = df.domain
    norm = df.text.str.casefold().str.split().str.join(" ")
    shared = df.assign(norm=norm).groupby("norm").group_id.agg(lambda x: sorted(set(x)))
    parent = {g: g for g in df.group_id}

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    for ids in shared:
        for x in ids[1:]:
            parent[find(x)] = find(ids[0])
    df.group_id = df.group_id.map(find)
    df["fold"] = -1
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for k, (_, idx) in enumerate(split.split(df, df.label, df.group_id)):
        df.loc[idx, "fold"] = k
    df.to_parquet(ROOT / "data/public.parquet", index=False)
    print(df.groupby("fold").label.agg(["size", "sum"]), flush=True)
    records = []
    for lang in ["en", "ru"]:
        pool = df.loc[(df.label == 0) & (df.lang == lang)].sample(frac=1, random_state=42)
        taken = {}
        for row in pool.itertuples():
            text = plain(row.text)
            words = text.split()
            if not (600 <= len(text) <= 7000) or len(set(w.lower() for w in words)) / len(words) < 0.3:
                continue
            if taken.get(row.domain, 0) >= 2:
                continue
            local = sum(r["lang"] == lang for r in records)
            mode = ["rewrite", "topic", "continue", "summary"][local % 4]
            target = min(220, max(70, int(len(words) * (0.65 if mode == "summary" else 1))))
            human = " ".join(words[:target])
            sid = "own-" + row.id
            records.append(
                dict(
                    id=sid,
                    text=human,
                    label=0,
                    generator="human",
                    lang=lang,
                    length=len(human),
                    url=row.url,
                    domain=row.domain,
                    group_id=row.group_id,
                    fold=row.fold,
                    source_id=row.id,
                    source_text=" ".join(words[:350]),
                    mode=mode,
                    target_words=target,
                    source="provided_public_human",
                )
            )
            taken[row.domain] = taken.get(row.domain, 0) + 1
            if local + 1 == 120:
                break
        if sum(r["lang"] == lang for r in records) != 120:
            raise ValueError("Too few human sources")
    sources = pd.DataFrame(records)
    if (ROOT / "data/cc_sample.parquet").exists():
        sources = add_external(sources, df)
    sources.to_parquet(ROOT / "data/human_sources.parquet", index=False)
    print("Human sources", sources.groupby(["lang", "mode"]).size(), flush=True)


def make_prompt(row):
    language = "Russian" if row.lang == "ru" else "English"
    common = f"Write in {language}. Return only the document text, without a preface, headings, Markdown, bullet lists or explanations. "
    target = f"Aim for about {row.target_words} words. "
    if row.mode == "rewrite":
        return (
            common
            + target
            + "Rewrite the following page in different words, keeping its topic and facts:\n"
            + row.source_text
        )
    if row.mode == "summary":
        return (
            common
            + target
            + "Summarize the main information from this page in connected prose:\n"
            + row.source_text
        )
    if row.mode == "topic":
        topic = re.split(r"[.!?]\s", row.text, maxsplit=1)[0][:300]
        return common + target + "Write an informative web paragraph on this topic:\n" + topic
    prefix = " ".join(row.text.split()[:25])
    return (
        common
        + f"Write about {max(40, row.target_words - 25)} new words. Continue this beginning. Return only the continuation:\n"
        + prefix
    )


def generate():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    torch.set_num_threads(4)
    sources = pd.read_parquet(ROOT / "data/human_sources.parquet")
    out = ROOT / "data/generated"
    out.mkdir(exist_ok=True)
    plan_path = ROOT / "data/generation_plan.json"
    plan = json.loads(plan_path.read_text())
    for mi, item in enumerate(CFG["generators"]):
        slug = item["id"].replace("/", "--")
        path = out / (slug + ".jsonl")
        done = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
        ids = {r["source_id"] for r in done}
        todo = sources.loc[sources.lang.isin(item["languages"]) & ~sources.source_id.isin(ids)]
        if todo.empty:
            print("Already generated", slug, flush=True)
            continue
        print("Loading", item["id"], "remaining", len(todo), flush=True)
        download(item)
        loc = model_location(item)
        tok = AutoTokenizer.from_pretrained(
            loc, revision=item["revision"], local_files_only=True, padding_side="left"
        )
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = (
            AutoModelForCausalLM.from_pretrained(
                loc,
                revision=item["revision"],
                local_files_only=True,
                dtype=torch.float16,
                attn_implementation="sdpa",
            )
            .to("cuda")
            .eval()
        )
        for start, batch_plan in enumerate(plan[item["id"]]):
            if all(sid in ids for sid in batch_plan["source_ids"]):
                continue
            batch = (
                sources.set_index("source_id", drop=False)
                .loc[batch_plan["source_ids"]]
                .reset_index(drop=True)
            )
            prompts = [make_prompt(r) for r in batch.itertuples()]
            chats = [
                tok.apply_chat_template(
                    [{"role": "user", "content": p}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for p in prompts
            ]
            inputs = tok(chats, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
            limit = batch_plan["max_new_tokens"]
            set_seed(batch_plan["seed"])
            t = time.perf_counter()
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=limit,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    pad_token_id=tok.pad_token_id,
                )
            raw = tok.batch_decode(outputs[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
            with path.open("a", encoding="utf-8") as f:
                for row, prompt, answer in zip(batch.itertuples(), prompts, raw):
                    if row.source_id in ids:
                        continue
                    answer = answer.strip()
                    text = answer
                    if row.mode == "continue":
                        text = " ".join(row.text.split()[:25]) + " " + text
                    record = {
                        **row._asdict(),
                        "id": f"{row.id}-{mi}",
                        "text": text,
                        "label": 1,
                        "generator": item["id"],
                        "length": len(text),
                        "raw": answer,
                        "prompt": prompt,
                        "model_revision": item["revision"],
                        "max_new_tokens": limit,
                        "generation_seconds_batch": time.perf_counter() - t,
                        "generation_seed": batch_plan["seed"],
                        "generation_batch_size": len(batch),
                    }
                    record.pop("Index", None)
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
            ids.update(batch.source_id)
            if start % 5 == 0:
                print(
                    slug,
                    "completed",
                    len(ids),
                    "/",
                    len(sources.loc[sources.lang.isin(item["languages"])]),
                    flush=True,
                )
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    all_rows = []
    for p in sorted(out.glob("*.jsonl")):
        all_rows.extend(json.loads(s) for s in p.read_text(encoding="utf-8").splitlines())
    ai = pd.DataFrame(all_rows)
    return pd.concat([sources.assign(raw=None, prompt=None), ai], ignore_index=True)


def prepare_pairs(raw):
    path = ROOT / "data/paired_corpus.parquet"
    rows = []
    en_counts = {}
    for sid, part in raw.groupby("source_id", sort=False):
        human = part.loc[part.label == 0].iloc[0]
        if human.lang == "en":
            i = en_counts.get(human["mode"], 0)
            en_counts[human["mode"]] = i + 1
            qwen = ["Qwen/Qwen3-1.7B", "Qwen/Qwen2.5-1.5B-Instruct"][i % 2]
            part = part.loc[
                part.label.eq(0) | part.generator.isin([qwen, "HuggingFaceTB/SmolLM2-1.7B-Instruct"])
            ]
        if len(part) != 3 or part.label.sum() != 2:
            raise ValueError("Expected one human and two AI variants per source")
        words = [plain(t).split() for t in part.text]
        budget = min(map(len, words))
        if budget < 40:
            continue
        group_rows = []
        for (_, r), tokens in zip(part.iterrows(), words):
            item = r.to_dict()
            item["text"] = " ".join(tokens[:budget])
            item["length"] = len(item["text"])
            item["matched_words"] = budget
            group_rows.append(item)
        wrong = False
        for item in group_rows:
            pattern = r"[А-Яа-яЁё]" if item["lang"] == "ru" else r"[A-Za-z]"
            share = len(re.findall(pattern, item["text"])) / max(sum(c.isalpha() for c in item["text"]), 1)
            if share < 0.5:
                wrong = True
        if wrong:
            continue
        unique = {" ".join(item["text"].casefold().split()) for item in group_rows}
        if len(unique) != len(group_rows):
            continue
        rows.extend(group_rows)
    corpus = pd.DataFrame(rows)
    corpus.to_parquet(path, index=False)
    print(len(corpus), "текстов из", corpus.source_id.nunique(), "источников")
    return corpus


if __name__ == "__main__":
    collect_cc()
    prepare()
    paired = prepare_pairs(generate())
    public = pd.read_parquet(ROOT / "data/public.parquet")
    data = pd.concat([public.assign(dataset="public"), paired.assign(dataset="paired")], ignore_index=True)
    data.groupby(["dataset", "fold", "lang", "label"]).size().rename("n").reset_index().to_csv(
        ROOT / "results/data_splits.csv", index=False
    )
    collect_ood()
    from src.edits import prepare_edits

    prepare_edits()
