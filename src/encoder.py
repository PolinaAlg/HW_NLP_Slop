import gc
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
    set_seed,
)

from src.features import CFG, model_location

ROOT = Path(__file__).resolve().parents[1]
ITEM = CFG["embedding"]


def threshold(y, s):
    candidates = np.unique(np.quantile(s, np.linspace(0.01, 0.99, 197)))
    return float(max(candidates, key=lambda t: f1_score(y, s >= t)))


def make_model():
    model = AutoModelForSequenceClassification.from_pretrained(
        model_location(ITEM), num_labels=2, local_files_only=True, attn_implementation="sdpa"
    )
    model.get_input_embeddings().weight.requires_grad_(False)
    return model


def loader(texts, tok, labels=None, shuffle=False, batch_size=8):
    encoded = tok([t[:10000] for t in texts], truncation=True, max_length=384)
    rows = []
    for i in range(len(texts)):
        row = {k: v[i] for k, v in encoded.items()}
        if labels is not None:
            row["labels"] = int(labels[i])
        rows.append(row)
    return DataLoader(
        rows,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=DataCollatorWithPadding(tok, pad_to_multiple_of=8),
        generator=torch.Generator().manual_seed(42),
    )


def score_loader(model, batches, device):
    model.eval()
    scores = []
    with torch.inference_mode():
        for batch in batches:
            batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                logits = model(**batch).logits
            scores.extend(logits.float().softmax(-1)[:, 1].cpu().numpy())
    return np.asarray(scores)


def fit_encoder(texts, y, val_texts, val_y, path, epochs=3, seed=42, final_threshold=None):
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is needed for encoder training")
    torch.set_num_threads(4)
    set_seed(seed)
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(model_location(ITEM), local_files_only=True)
    batches = loader(texts, tok, y, shuffle=True, batch_size=8)
    validation = loader(val_texts, tok, batch_size=24) if val_texts is not None else None
    model = make_model().to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=0.01)
    total = epochs * len(batches)
    scheduler = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    scaler = torch.amp.GradScaler("cuda")
    counts = np.bincount(y, minlength=2)
    weights = torch.tensor(len(y) / (2 * counts), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    best = -1
    history = []
    best_scores = None
    best_info = None
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for step, batch in enumerate(batches):
            labels = batch.pop("labels").to(device)
            inputs = {k: v.to(device) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(**inputs).logits
                loss = loss_fn(logits.float(), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            scaler.step(opt)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.detach())
            if step % 100 == 0:
                print(
                    "Encoder epoch",
                    epoch,
                    "step",
                    step,
                    "/",
                    len(batches),
                    "loss",
                    round(float(loss.detach()), 4),
                    flush=True,
                )
        s = score_loader(model, validation, device) if validation is not None else None
        ap = float(average_precision_score(val_y, s)) if s is not None else None
        history.append({"epoch": epoch, "train_loss": total_loss / len(batches), "val_ap": ap})
        print("Encoder epoch result", history[-1], flush=True)
        save = (ap > best) if ap is not None else (epoch == epochs)
        if save:
            if ap is not None:
                best = ap
            best_scores = s
            cut = threshold(val_y, s) if s is not None else final_threshold
            names = {n for n, p in model.named_parameters() if p.requires_grad}
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in names}
            info = {
                "kind": "encoder",
                "threshold": cut,
                "best_epoch": epoch,
                "validation_ap": ap,
                "max_tokens": 384,
                "max_chars": 10000,
                "seed": seed,
                "learning_rate": 2e-5,
                "epochs_limit": epochs,
                "trainable_parameters": trainable,
                "frozen_word_embeddings": True,
                "base": ITEM,
            }
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": state, "info": info}, path)
            best_info = info
    del model, opt, scheduler, scaler, logits, loss, inputs
    gc.collect()
    torch.cuda.empty_cache()
    return best_scores, best_info, history


def predict_encoder(texts, path):
    torch.set_num_threads(4)
    set_seed(42)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    tok = AutoTokenizer.from_pretrained(model_location(ITEM), local_files_only=True)
    model = make_model()
    result = model.load_state_dict(saved["state"], strict=False)
    if result.unexpected_keys or result.missing_keys != [
        model.base_model_prefix + ".embeddings.word_embeddings.weight"
    ]:
        raise ValueError("Encoder checkpoint is incomplete")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    scores = score_loader(model, loader(texts, tok, batch_size=24), device)
    info = saved["info"]
    del model, saved
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return scores, info
