import hashlib
import html
import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import requests
from huggingface_hub import HfApi, hf_hub_download
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [("en", "HuggingFaceFW/fineweb", "sample-10BT"), ("ru", "HuggingFaceFW/fineweb-2", "rus_Cyrl")]


def fetch(spec, session):
    lang, dataset, config, offset = spec
    path = ROOT / "data/cc_raw" / f"{lang}_{offset}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    params = dict(dataset=dataset, config=config, split="train", offset=int(offset), length=100)
    r = session.get("https://datasets-server.huggingface.co/rows", params=params, timeout=120)
    r.raise_for_status()
    value = r.json()
    value["lang"] = lang
    value["block"] = f"{lang}-{offset}"
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return value


def collect_cc():
    if (ROOT / "data/cc_sample.parquet").exists():
        return
    (ROOT / "data/cc_raw").mkdir(exist_ok=True)
    jobs = []
    sizes = []
    rng = np.random.default_rng(42)
    for lang, dataset, config in SOURCES:
        r = requests.get(
            "https://datasets-server.huggingface.co/size",
            params=dict(dataset=dataset, config=config),
            timeout=120,
        )
        r.raise_for_status()
        info = r.json()
        n = next(s["num_rows"] for s in info["size"]["splits"] if s["split"] == "train")
        sizes.append(dict(lang=lang, dataset=dataset, config=config, n_rows=n))
        offsets = rng.integers(0, n - 100, size=70)
        jobs.extend((lang, dataset, config, int(o)) for o in offsets)
    with requests.Session() as session:
        retries = Retry(total=4, backoff_factor=2, status_forcelist=[429, 502, 503])
        session.mount("https://", HTTPAdapter(max_retries=retries))
        results = [fetch(job, session) for job in jobs]
    rows = []
    truncated = 0
    for b in results:
        for item in b["rows"]:
            if item.get("truncated_cells"):
                truncated += 1
                continue
            r = item["row"]
            rows.append(
                dict(
                    id=hashlib.sha256(r["id"].encode()).hexdigest()[:20],
                    text=r["text"],
                    url=r["url"],
                    date=r["date"],
                    year=int(r["date"][:4]),
                    dump=r["dump"],
                    lang=b["lang"],
                    length=len(r["text"]),
                    block=b["block"],
                    row_idx=item["row_idx"],
                )
            )
    df = pd.DataFrame(rows).drop_duplicates("id").sort_values(["lang", "row_idx"]).reset_index(drop=True)
    df["domain"] = df.url.map(lambda u: (urlsplit(u).hostname or "").lower().removeprefix("www."))
    df.to_parquet(ROOT / "data/cc_sample.parquet", index=False)
    (ROOT / "data/cc_sampling.json").write_text(
        json.dumps(
            dict(
                sources=sizes,
                seed=42,
                blocks_per_language=70,
                rows_per_block=100,
                truncated_rows_removed=truncated,
                n_docs=len(df),
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(df.groupby(["year", "lang"]).size(), flush=True)


RAW = ROOT / "data/ood_raw"


def rows(dataset, config, split, offset):
    p = RAW / (dataset.replace("/", "--") + "-" + str(offset) + ".json")
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))["rows"]
    r = requests.get(
        "https://datasets-server.huggingface.co/rows",
        params=dict(dataset=dataset, config=config, split=split, offset=offset, length=100),
        timeout=120,
    )
    r.raise_for_status()
    p.write_text(r.text, encoding="utf-8")
    return r.json()["rows"]


def clean(text):
    text = re.sub(r"</?(?:p|div|li|pre|h\d|br)[^>]*>", "\n", text)
    return html.unescape(re.sub("<[^>]+>", "", text)).strip()


def collect_ood():
    if (ROOT / "data/ood_sources.parquet").exists():
        print("Using saved OOD sources", flush=True)
        return
    RAW.mkdir(exist_ok=True)
    records = []
    repo = "HuggingFaceH4/stack-exchange-preferences"
    revision = HfApi().dataset_info(repo).sha
    for offset in [0, 100, 5000000, 7000000]:
        for item in rows(repo, "default", "train", offset):
            r = item["row"]
            date = r["date"]
            if not date or date[:4] > "2021":
                continue
            answer = max(r["answers"], key=lambda x: x["pm_score"])
            raw = r["question"] + "\n" + answer["text"]
            genre = "forum"
            if "<code" in raw:
                continue
            if sum(x["genre"] == genre for x in records) >= 16:
                continue
            text = "Question: " + clean(r["question"]) + "\nAnswer: " + clean(answer["text"])
            if not 400 <= len(text) <= 5000:
                continue
            url = r["metadata"][0]
            sid = "se-" + str(r["qid"]) + "-" + str(offset)
            if any(x["url"] == url for x in records):
                continue
            records.append(
                dict(
                    id=sid,
                    text=text,
                    label=0,
                    generator="human",
                    lang="en",
                    length=len(text),
                    source_id=sid,
                    group_id=url,
                    url=url,
                    genre=genre,
                    source=repo,
                    source_revision=revision,
                    author=answer.get("author"),
                    author_profile=answer.get("author_profile"),
                    answer_id=answer.get("answer_id"),
                    question_author_profile=r["metadata"][2],
                    date=date,
                    license="CC-BY-SA; dataset card 4.0, original versions depend on contribution date",
                    changes="HTML tags removed; question and answer joined",
                    raw_html=raw,
                )
            )
        if len(records) >= 16:
            break
    repo = "lvwerra/stack-exchange-paired"
    revision = "0c0a1bc27a253683bdcdd061007b82bfc7bbddb1"
    for offset in [0, 100, 200, 300]:
        for item in rows(repo, "default", "test", offset):
            r = item["row"]
            text = r["question"]
            if not r["date"] or r["date"][:4] > "2021":
                continue
            if not 400 <= len(text) <= 5000:
                continue
            if not re.search(
                r"(?m)^ {4}\S|^" + chr(96) * 3 + r"|\bdef \w+\(|\bpublic (?:static|class)|#include", text
            ):
                continue
            sid = "so-" + str(r["qid"])
            url = r["metadata"][0]
            if any(x["url"] == url for x in records):
                continue
            records.append(
                dict(
                    id=sid,
                    text=text,
                    label=0,
                    generator="human",
                    lang="en",
                    length=len(text),
                    source_id=sid,
                    group_id=url,
                    url=url,
                    genre="code",
                    source=repo,
                    source_revision=revision,
                    author=None,
                    author_profile=r["metadata"][2],
                    date=r["date"],
                    license="Stack Exchange CC-BY-SA; version depends on contribution date",
                    changes="question only; upstream HTML-to-Markdown conversion",
                )
            )
            if sum(x["genre"] == "code" for x in records) == 16:
                break
        if sum(x["genre"] == "code" for x in records) == 16:
            break
    repo = "qiaojin/PubMedQA"
    revision = "9001f2853fb87cab8d220904e0de81ac6973b318"
    path = hf_hub_download(
        repo,
        "pqa_labeled/train-00000-of-00001.parquet",
        repo_type="dataset",
        revision=revision,
        local_dir=str(RAW / "pubmedqa"),
    )
    df = pd.read_parquet(path).sample(frac=1, random_state=42)
    counts = {"science": 0, "qa": 0}
    for r in df.itertuples():
        genre = "science" if counts["science"] < 16 else "qa"
        if counts[genre] >= 16:
            break
        text = (
            "\n".join(r.context["contexts"])
            if genre == "science"
            else "Question: " + r.question + "\nAnswer: " + r.long_answer
        )
        if not 400 <= len(text) <= 5000:
            continue
        sid = "pm-" + str(r.pubid)
        counts[genre] += 1
        records.append(
            dict(
                id=sid,
                text=text,
                label=0,
                generator="human",
                lang="en",
                length=len(text),
                source_id=sid,
                group_id=sid,
                url="https://pubmed.ncbi.nlm.nih.gov/" + str(r.pubid) + "/",
                genre=genre,
                source=repo,
                source_revision=revision,
                author=None,
                author_profile=None,
                date="dataset published 2019",
                license="MIT dataset; underlying abstracts retain original rights",
                changes="abstract paragraphs joined"
                if genre == "science"
                else "question and expert long answer joined",
            )
        )
    out = pd.DataFrame(records)
    if set(out.genre) != set(["forum", "code", "science", "qa"]):
        raise ValueError("Missing genre")
    out.to_parquet(ROOT / "data/ood_sources.parquet", index=False)
    print(out.groupby("genre").size(), flush=True)
