import gc
import json
import math
import re
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from src.features import CFG, download, model_location

ROOT = Path(__file__).resolve().parents[1]


def generate_edits():
    public = pd.read_parquet(ROOT / "data/public.parquet")
    cases = []
    for label, kind in [(1, "paraphrase"), (0, "light_edit")]:
        for lang in ["en", "ru"]:
            pool = public.loc[
                (public.fold == 0)
                & (public.label == label)
                & (public.lang == lang)
                & public.length.between(500, 4000)
            ]
            for row in pool.sample(n=min(8, len(pool)), random_state=42).to_dict("records"):
                row.update(
                    source_id=row["id"],
                    id="attack-" + kind + "-" + row["id"],
                    condition=kind,
                    original_text=row["text"],
                )
                cases.append(row)
    for row in pd.read_parquet(ROOT / "data/ood_sources.parquet").to_dict("records"):
        row.update(condition="ood_rewrite", original_text=row["text"])
        cases.append(row)
    p = ROOT / "data/robustness_generated.jsonl"
    done = [json.loads(s) for s in p.read_text(encoding="utf-8").splitlines()] if p.exists() else []
    ids = {r["id"] for r in done}
    todo = [r for r in cases if r["id"] not in ids and r["id"] + "-ai" not in ids]
    if todo:
        item = CFG["generators"][1]
        download(item)
        path = model_location(item)
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
        tok.pad_token = tok.pad_token or tok.eos_token
        model = (
            AutoModelForCausalLM.from_pretrained(
                path, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa"
            )
            .to("cuda")
            .eval()
        )
        torch.set_num_threads(4)
        for start in range(0, len(cases), 8):
            batch = cases[start : start + 8]
            if all(r["id"] in ids or r["id"] + "-ai" in ids for r in batch):
                continue
            prompts = []
            for r in batch:
                lang = "Russian" if r["lang"] == "ru" else "English"
                if r["condition"] == "light_edit":
                    task = "Correct only obvious spelling and grammar errors. Preserve wording, structure and all facts. Change at most five percent of words. If no corrections are needed, copy the original."
                elif r["condition"] == "paraphrase":
                    task = "Paraphrase this document naturally using different sentence structures and vocabulary. Preserve the facts, genre, language and approximate length. Do not add a preface."
                else:
                    task = "Rewrite this document in different words, keeping the facts, genre, formatting and approximate length. Preserve any code and scientific terminology."
                prompts.append(
                    "Write in "
                    + lang
                    + ". Return only the revised document.\n"
                    + task
                    + "\nDOCUMENT:\n"
                    + r["text"][:6000]
                )
            chats = [
                tok.apply_chat_template(
                    [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
                )
                for q in prompts
            ]
            x = tok(chats, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
            limit = min(1000, max(256, max(len(tok.encode(r["text"])) for r in batch) + 80))
            set_seed(4000 + start)
            with torch.inference_mode():
                y = model.generate(
                    **x,
                    max_new_tokens=limit,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=tok.pad_token_id,
                )
            answers = tok.batch_decode(y[:, x.input_ids.shape[1] :], skip_special_tokens=True)
            with p.open("a", encoding="utf-8") as f:
                for r, answer, prompt in zip(batch, answers, prompts):
                    if r["id"] in ids or r["id"] + "-ai" in ids:
                        continue
                    r.update(
                        text=answer.strip(),
                        length=len(answer.strip()),
                        prompt=prompt,
                        attacker=item["id"],
                        model_revision=item["revision"],
                        generation_seed=4000 + start,
                    )
                    if r["condition"] == "ood_rewrite":
                        r.update(id=r["id"] + "-ai", label=1, generator=item["id"])
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print("Robustness generation", start + len(batch), "/", len(cases), flush=True)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    generated = pd.DataFrame([json.loads(s) for s in p.read_text(encoding="utf-8").splitlines()])
    human = pd.read_parquet(ROOT / "data/ood_sources.parquet").assign(condition="ood_original")
    attacks = generated.loc[generated.condition != "ood_rewrite"]
    originals = []
    for r in attacks.to_dict("records"):
        r.update(
            id=r["id"] + "-original",
            text=r["original_text"],
            length=len(r["original_text"]),
            condition=r["condition"] + "_original",
        )
        originals.append(r)
    df = pd.concat([generated, human, pd.DataFrame(originals)], ignore_index=True)
    return df


def substitutions(version):
    path = ROOT / ("data/controlled_edits.jsonl" if version == 1 else "data/controlled_edits_v2.jsonl")
    if path.exists():
        return
    raw = [
        json.loads(line)
        for line in (ROOT / "data/robustness_generated.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    sources = [
        {**r, "text": r["original_text"], "label": 0, "generator": "human"}
        for r in raw
        if r["condition"] == "light_edit"
    ]
    pending = sources
    ids = set()
    item = CFG["generators"][1 if version == 1 else 0]
    download(item)
    loc = model_location(item)
    torch.set_num_threads(4)
    set_seed(42)
    tok = AutoTokenizer.from_pretrained(loc, local_files_only=True, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            loc, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    targets = [
        "nicely",
        "anxious",
        "stories",
        "supportive",
        "Basic",
        "Recently",
        "reliable",
        "urgent",
        "сообщают",
        "строгий",
        "могли",
        "мощнейших",
        "Смотреть",
        "Статистика",
        "расказать",
        "несложные",
    ]
    target_by_id = {r["source_id"]: w for r, w in zip(sources, targets)}
    for attempt in range(6 if version == 1 else 3):
        if not pending:
            break
        jobs = []
        for r in pending:
            if version == 1:
                pattern = r"\b[А-Яа-яЁё]{4,18}\b" if r["lang"] == "ru" else r"\b[A-Za-z]{4,18}\b"
                candidates = [m for m in re.finditer(pattern, r["text"][:600]) if m.start() > 30]
                m = candidates[attempt % len(candidates)]
                old = m.group()
            else:
                old = target_by_id[r["source_id"]]
                m = re.search(re.escape(old), r["text"])
                if m is None:
                    raise ValueError("Chosen word absent: " + old)
            context = r["text"][
                max(0, m.start() - (120 if version == 1 else 160)) : m.end() + (200 if version == 1 else 160)
            ]
            if r["lang"] == "ru":
                prompt = f'Если в слове опечатка, исправь ее, иначе подбери один русский синоним к слову "{old}" в этом контексте. Сохрани форму и смысл. Ответь только одним словом, без пояснений.\nКонтекст: {context}\nСиноним:'
            else:
                prompt = f'Give one common English synonym for "{old}" in this context. Keep the grammatical form and meaning. Return one word only.\nContext: {context}\nSynonym:'
            if version == 1:
                if r["lang"] == "ru":
                    prompt = f'Подбери один русский синоним к слову "{old}" в этом контексте. Сохрани форму и смысл. Ответь только одним словом, без пояснений.\nКонтекст: {context}\nСиноним:'
                else:
                    prompt = f'Give one English synonym for "{old}" in this context. Keep the grammatical form and meaning. Return one word only.\nContext: {context}\nSynonym:'
            jobs.append((r, m.start(), m.end(), old, prompt))
        failed = []
        for start in range(0, len(jobs), 8):
            batch = jobs[start : start + 8]
            chats = [
                tok.apply_chat_template(
                    [{"role": "user", "content": j[4]}],
                    tokenize=False,
                    add_generation_prompt=True,
                    **({"enable_thinking": False} if version == 2 else {}),
                )
                for j in batch
            ]
            inputs = tok(chats, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
            with torch.inference_mode():
                out = model.generate(
                    **inputs,
                    max_new_tokens=16 if version == 1 else 32,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                )
            answers = tok.batch_decode(out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
            with path.open("a", encoding="utf-8") as f:
                for job, answer in zip(batch, answers):
                    r, a, b, old, prompt = job
                    new = answer.strip().strip("\"'. ,:;")
                    pattern = r"[А-Яа-яЁё]+" if r["lang"] == "ru" else r"[A-Za-z]+"
                    if not re.fullmatch(pattern, new) or new.casefold() == old.casefold():
                        failed.append(r)
                        continue
                    if old.istitle():
                        new = new.capitalize()
                    elif old.isupper():
                        new = new.upper()
                    original = r["text"]
                    text = original[:a] + new + original[b:]
                    record = {
                        **r,
                        "id": "controlled-" + r["source_id"],
                        "text": text,
                        "original_text": original,
                        "length": len(text),
                        "condition": "light_edit",
                        "label": 0,
                        "generator": "human",
                        "word_old": old,
                        "word_new": new,
                        "word_start": a,
                        "prompt": prompt,
                        "raw_word_answer": answer,
                        "attacker": item["id"],
                        "model_revision": item["revision"],
                    }
                    record = {
                        k: None if isinstance(v, float) and not math.isfinite(v) else v
                        for k, v in record.items()
                    }
                    f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    ids.add(r["source_id"])
                    print(old, "->", new, flush=True)
        pending = failed
    if pending:
        print(
            "No single-word answer for",
            len(pending),
            "sources; proposals need manual semantic review",
            flush=True,
        )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("Controlled edits ready", len(ids), flush=True)


def prepare_edits():
    df = generate_edits()
    substitutions(1)
    substitutions(2)
    choices = pd.read_csv(ROOT / "data/edits.csv", dtype=str)
    rows = []
    for filename, sid in zip(choices.file, choices.source_id):
        candidates = [
            json.loads(s) for s in (ROOT / "data" / filename).read_text(encoding="utf-8").splitlines()
        ]
        r = next(r for r in candidates if r["source_id"] == sid)
        edited = dict(r)
        edited["id"] = "controlled-" + sid
        edited["condition"] = "light_edit"
        original = dict(r)
        original.update(
            id="controlled-" + sid + "-original",
            text=r["original_text"],
            length=len(r["original_text"]),
            condition="light_edit_original",
        )
        rows.extend([original, edited])
    new = pd.DataFrame(rows).dropna(axis=1, how="all")
    df.loc[df.condition.eq("light_edit_original"), "condition"] = "free_edit_original"
    mask = df.condition.eq("light_edit")
    df.loc[mask, "condition"] = "free_edit"
    df.loc[mask, "source_label"] = 0
    df.loc[mask, "label"] = 1
    final = pd.concat([df, new], ignore_index=True)
    final.to_parquet(ROOT / "data/robustness.parquet", index=False)
    print(final.condition.value_counts())
