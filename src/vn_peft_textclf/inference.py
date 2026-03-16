from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding

from .data import build_prediction_dataset, prepare_prediction_dataframe, read_table
from .utils import pick_device


def predict_logits(model, tokenizer, dataset, batch_size: int = 16, device: str | None = None) -> np.ndarray:
    torch_device = pick_device(device)
    model.to(torch_device)
    model.eval()

    collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=8 if torch.cuda.is_available() else None)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)

    all_logits = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(torch_device) for k, v in batch.items()}
            outputs = model(**batch)
            logits = outputs.logits.detach().cpu().numpy()
            all_logits.append(logits)

    if not all_logits:
        return np.empty((0, model.config.num_labels))
    return np.concatenate(all_logits, axis=0)


def load_prediction_dataframe(
    input_file: str | Path,
    cfg: dict,
) -> pd.DataFrame:
    df = read_table(
        input_file,
        delimiter=cfg["data"]["delimiter"],
        encoding=cfg["data"]["encoding"],
    )
    return prepare_prediction_dataframe(df, cfg)


def build_prediction_dataset_from_file(
    input_file: str | Path,
    cfg: dict,
    tokenizer,
):
    df = load_prediction_dataframe(input_file=input_file, cfg=cfg)
    dataset = build_prediction_dataset(df, tokenizer=tokenizer, max_length=int(cfg["model"]["max_length"]))
    return df, dataset


def build_prediction_dataset_from_texts(texts: Iterable[str], cfg: dict, tokenizer):
    df = pd.DataFrame({cfg["data"]["text_column"]: list(texts)})
    df = prepare_prediction_dataframe(df, cfg)
    dataset = build_prediction_dataset(df, tokenizer=tokenizer, max_length=int(cfg["model"]["max_length"]))
    return df, dataset
