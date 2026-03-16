from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .text import build_text_preprocessor, preprocess_texts


LOGGER = logging.getLogger(__name__)


@dataclass
class DatasetBundle:
    train_dataset: Dataset
    valid_dataset: Optional[Dataset]
    test_dataset: Optional[Dataset]
    train_df: pd.DataFrame
    valid_df: Optional[pd.DataFrame]
    test_df: Optional[pd.DataFrame]
    classes: List[str]
    label_to_id: Dict[str, int]
    id_to_label: Dict[int, str]


class EncodedTextDataset(Dataset):
    def __init__(self, encodings: Dict[str, List[int]], labels: Optional[List[int]] = None):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        any_key = next(iter(self.encodings.keys()))
        return len(self.encodings[any_key])

    def __getitem__(self, idx: int) -> Dict[str, List[int] | int]:
        item = {key: values[idx] for key, values in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = int(self.labels[idx])
        return item


def _read_json_or_jsonl(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".jsonl":
        return pd.read_json(path, orient="records", lines=True)
    return pd.read_json(path)


def read_table(path: str | Path, delimiter: str = ",", encoding: str = "utf-8") -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, sep=delimiter, encoding=encoding)
    if suffix == ".tsv":
        return pd.read_csv(path, sep="\t", encoding=encoding)
    if suffix in {".json", ".jsonl"}:
        return _read_json_or_jsonl(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type for {path}.")


def truncate_df(df: Optional[pd.DataFrame], max_rows: Optional[int]) -> Optional[pd.DataFrame]:
    if df is None or max_rows is None:
        return df
    return df.iloc[: int(max_rows)].copy()


def _validate_columns(df: pd.DataFrame, required: List[str], split_name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in {split_name} dataframe.")


def load_raw_splits(cfg: dict) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    data_cfg = cfg["data"]
    text_col = data_cfg["text_column"]
    label_col = data_cfg["label_column"]

    if data_cfg.get("train_file"):
        train_df = read_table(
            data_cfg["train_file"],
            delimiter=data_cfg["delimiter"],
            encoding=data_cfg["encoding"],
        )
        valid_df = (
            read_table(data_cfg["valid_file"], delimiter=data_cfg["delimiter"], encoding=data_cfg["encoding"])
            if data_cfg.get("valid_file")
            else None
        )
        test_df = (
            read_table(data_cfg["test_file"], delimiter=data_cfg["delimiter"], encoding=data_cfg["encoding"])
            if data_cfg.get("test_file")
            else None
        )
    else:
        input_df = read_table(
            data_cfg["input_file"],
            delimiter=data_cfg["delimiter"],
            encoding=data_cfg["encoding"],
        )
        split_col = data_cfg.get("split_column")
        if split_col:
            if split_col not in input_df.columns:
                raise ValueError(f"split column '{split_col}' not found in input file.")
            split_values = data_cfg.get("split_values", {"train": "train", "valid": "valid", "test": "test"})
            train_df = input_df[input_df[split_col] == split_values["train"]].copy()
            valid_df = input_df[input_df[split_col] == split_values["valid"]].copy()
            test_df = input_df[input_df[split_col] == split_values["test"]].copy()
        else:
            val_size = float(data_cfg.get("val_size", 0.1))
            test_size = float(data_cfg.get("test_size", 0.1))
            stratify = input_df[label_col] if bool(data_cfg.get("stratify", True)) else None

            train_df, temp_df = train_test_split(
                input_df,
                test_size=val_size + test_size,
                random_state=cfg["project"]["seed"],
                shuffle=True,
                stratify=stratify,
            )
            if len(temp_df) == 0:
                valid_df = None
                test_df = None
            elif val_size == 0:
                valid_df = None
                test_df = temp_df.copy()
            elif test_size == 0:
                valid_df = temp_df.copy()
                test_df = None
            else:
                temp_stratify = temp_df[label_col] if bool(data_cfg.get("stratify", True)) else None
                valid_ratio_within_temp = val_size / (val_size + test_size)
                valid_df, test_df = train_test_split(
                    temp_df,
                    test_size=1 - valid_ratio_within_temp,
                    random_state=cfg["project"]["seed"],
                    shuffle=True,
                    stratify=temp_stratify,
                )

    _validate_columns(train_df, [text_col, label_col], "train")
    if valid_df is not None:
        _validate_columns(valid_df, [text_col, label_col], "valid")
    if test_df is not None:
        _validate_columns(test_df, [text_col, label_col], "test")

    train_df = truncate_df(train_df, data_cfg.get("max_train_samples"))
    valid_df = truncate_df(valid_df, data_cfg.get("max_valid_samples"))
    test_df = truncate_df(test_df, data_cfg.get("max_test_samples"))

    train_df = train_df.reset_index(drop=True)
    valid_df = valid_df.reset_index(drop=True) if valid_df is not None else None
    test_df = test_df.reset_index(drop=True) if test_df is not None else None

    return train_df, valid_df, test_df


def build_label_mapping(train_labels: List[str], explicit_label_list: Optional[List[str]] = None) -> Tuple[List[str], Dict[str, int], Dict[int, str]]:
    if explicit_label_list:
        classes = [str(x) for x in explicit_label_list]
    else:
        seen = []
        seen_set = set()
        for label in train_labels:
            label = str(label)
            if label not in seen_set:
                seen_set.add(label)
                seen.append(label)
        classes = seen
    label_to_id = {label: idx for idx, label in enumerate(classes)}
    id_to_label = {idx: label for label, idx in label_to_id.items()}
    return classes, label_to_id, id_to_label


def encode_labels(labels: List[str], label_to_id: Dict[str, int], split_name: str) -> List[int]:
    encoded = []
    unseen = set()
    for label in labels:
        key = str(label)
        if key not in label_to_id:
            unseen.add(key)
            continue
        encoded.append(label_to_id[key])
    if unseen:
        raise ValueError(f"Unseen labels in {split_name} split: {sorted(unseen)}")
    return encoded


def tokenize_texts(tokenizer, texts: List[str], max_length: int) -> Dict[str, List[int]]:
    return tokenizer(
        texts,
        truncation=True,
        padding=False,
        max_length=max_length,
    )


def prepare_dataset_bundle(cfg: dict, tokenizer) -> DatasetBundle:
    train_df, valid_df, test_df = load_raw_splits(cfg)
    text_col = cfg["data"]["text_column"]
    label_col = cfg["data"]["label_column"]

    preprocess_fn = build_text_preprocessor(cfg["preprocessing"], cfg["model"]["model_name"])

    LOGGER.info("Preprocessing training texts...")
    train_df = train_df.copy()
    train_df["processed_text"] = preprocess_texts(train_df[text_col].astype(str).tolist(), preprocess_fn, desc="train")

    if valid_df is not None:
        LOGGER.info("Preprocessing validation texts...")
        valid_df = valid_df.copy()
        valid_df["processed_text"] = preprocess_texts(valid_df[text_col].astype(str).tolist(), preprocess_fn, desc="valid")

    if test_df is not None:
        LOGGER.info("Preprocessing test texts...")
        test_df = test_df.copy()
        test_df["processed_text"] = preprocess_texts(test_df[text_col].astype(str).tolist(), preprocess_fn, desc="test")

    classes, label_to_id, id_to_label = build_label_mapping(
        train_df[label_col].astype(str).tolist(),
        explicit_label_list=cfg["data"].get("label_list"),
    )

    LOGGER.info("Tokenizing train split...")
    train_encodings = tokenize_texts(
        tokenizer,
        train_df["processed_text"].tolist(),
        max_length=int(cfg["model"]["max_length"]),
    )
    train_labels = encode_labels(train_df[label_col].astype(str).tolist(), label_to_id, split_name="train")
    train_dataset = EncodedTextDataset(train_encodings, train_labels)

    valid_dataset = None
    if valid_df is not None and len(valid_df) > 0:
        LOGGER.info("Tokenizing valid split...")
        valid_encodings = tokenize_texts(
            tokenizer,
            valid_df["processed_text"].tolist(),
            max_length=int(cfg["model"]["max_length"]),
        )
        valid_labels = encode_labels(valid_df[label_col].astype(str).tolist(), label_to_id, split_name="valid")
        valid_dataset = EncodedTextDataset(valid_encodings, valid_labels)

    test_dataset = None
    if test_df is not None and len(test_df) > 0:
        LOGGER.info("Tokenizing test split...")
        test_encodings = tokenize_texts(
            tokenizer,
            test_df["processed_text"].tolist(),
            max_length=int(cfg["model"]["max_length"]),
        )
        test_labels = encode_labels(test_df[label_col].astype(str).tolist(), label_to_id, split_name="test")
        test_dataset = EncodedTextDataset(test_encodings, test_labels)

    return DatasetBundle(
        train_dataset=train_dataset,
        valid_dataset=valid_dataset,
        test_dataset=test_dataset,
        train_df=train_df,
        valid_df=valid_df,
        test_df=test_df,
        classes=classes,
        label_to_id=label_to_id,
        id_to_label=id_to_label,
    )


def prepare_prediction_dataframe(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    text_col = cfg["data"]["text_column"]
    if text_col not in df.columns:
        raise ValueError(f"Input file must contain '{text_col}' column.")
    preprocess_fn = build_text_preprocessor(cfg["preprocessing"], cfg["model"]["model_name"])
    df = df.copy()
    df["processed_text"] = preprocess_texts(df[text_col].astype(str).tolist(), preprocess_fn, desc="predict")
    return df


def build_prediction_dataset(df: pd.DataFrame, tokenizer, max_length: int) -> EncodedTextDataset:
    encodings = tokenize_texts(tokenizer, df["processed_text"].tolist(), max_length=max_length)
    return EncodedTextDataset(encodings, labels=None)
