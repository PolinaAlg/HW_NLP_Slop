import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import CFG, download

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.download:
        download(CFG["embedding"])
        return
    if not args.input or not args.output:
        parser.error("Укажите --input и --output")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from src.encoder import predict_encoder

    if args.input.suffix == ".parquet":
        data = pd.read_parquet(args.input, columns=["id", "text"])
    else:
        with args.input.open(encoding="utf-8-sig") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        data = pd.DataFrame(rows, columns=["id", "text"])
    if data.id.duplicated().any():
        raise ValueError("Повторяются id")
    if data.empty:
        pd.DataFrame(columns=["id", "score", "pred"]).to_csv(args.output, index=False)
        return
    scores, info = predict_encoder(data.text.tolist(), ROOT / "models/encoder_final.pt")
    scores = scores.astype(float)
    if not np.isfinite(scores).all():
        raise ValueError("Пропуски в оценках модели")
    pred = (scores >= info["threshold"]).astype(int)
    pd.DataFrame({"id": data.id, "score": scores, "pred": pred}).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
