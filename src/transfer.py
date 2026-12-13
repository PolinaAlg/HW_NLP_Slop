import gc
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EN = ROOT / "models/base/desklib--ai-text-detector-v1.01"
RU = ROOT / "models/base/toiletsandpaper--russian-ai-text-detector-modernbert"


def russian(text):
    letters = max(sum(c.isalpha() for c in text[:10000]), 1)
    return len(re.findall(r"[А-Яа-яЁё]", text[:10000])) / letters > 0.2


def transfer_features(texts):
    import torch
    import torch.nn as nn
    from transformers import (
        AutoConfig,
        AutoModel,
        AutoTokenizer,
        PreTrainedModel,
        PreTrainedTokenizerFast,
    )

    class Detector(PreTrainedModel):
        config_class = AutoConfig

        def __init__(self, config):
            super().__init__(config)
            self.model = AutoModel.from_config(config)
            self.classifier = nn.Linear(config.hidden_size, 1)
            self.post_init()

        def forward(self, input_ids, attention_mask):
            hidden = self.model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            return self.classifier(pooled).squeeze(-1)

    torch.set_num_threads(4)
    flags = np.array([russian(t) for t in texts], dtype=bool)
    logits = np.zeros(len(texts), dtype=np.float32)
    en_idx = np.flatnonzero(~flags)
    if len(en_idx):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tok = AutoTokenizer.from_pretrained(EN, local_files_only=True)
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = Detector.from_pretrained(EN, dtype=dtype, local_files_only=True).to(device).eval()
        with torch.inference_mode():
            for start in range(0, len(en_idx), 4):
                idx = en_idx[start : start + 4]
                batch = tok(
                    [texts[i][:10000] or " " for i in idx],
                    padding=True,
                    truncation=True,
                    max_length=768,
                    return_tensors="pt",
                ).to(device)
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
                    out = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
                logits[idx] = out.float().cpu().numpy()
                if start % 200 == 0:
                    print("Transfer EN", start, "/", len(en_idx), flush=True)
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    ru_idx = np.flatnonzero(flags)
    if len(ru_idx):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(
            str(RU / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        tok = PreTrainedTokenizerFast.from_pretrained(RU, local_files_only=True)
        names = [v.name for v in session.get_inputs()]
        for start in range(0, len(ru_idx), 8):
            idx = ru_idx[start : start + 8]
            batch = tok(
                [texts[i][:10000] or " " for i in idx],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="np",
            )
            inputs = {name: batch[name].astype(np.int64) for name in names}
            out = session.run(None, inputs)[0]
            logits[idx] = out[:, 1] - out[:, 0]
            if start % 200 == 0:
                print("Transfer RU", start, "/", len(ru_idx), flush=True)
        del session
    return np.column_stack([logits * (~flags), logits * flags, flags]).astype(np.float32)


def transfer_score(data):
    from scipy.special import expit
    from sklearn.metrics import average_precision_score

    path = ROOT / "data/transfer_val_features.npz"
    d = data[data.fold == 1]
    if path.exists():
        with np.load(path) as a:
            if not np.array_equal(a["ids"], d.id):
                raise ValueError("Изменились данные валидации")
            x = a["values"]
    else:
        import json

        from huggingface_hub import snapshot_download

        models = json.loads((ROOT / "results/transfer_sources.json").read_text())
        for m, folder in zip(models, [EN, RU]):
            snapshot_download(
                m["id"],
                revision=m["revision"],
                local_dir=str(folder),
                allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "model.onnx"],
            )
        x = transfer_features(d.text.tolist())
        np.savez_compressed(path, ids=d.id.to_numpy(dtype=str), values=x)
    print("AP готовых детекторов", average_precision_score(d.label, expit(x[:, 0] + x[:, 1])))
