from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

import yaml


DEFAULT_CONFIG: Dict[str, Any] = {
    "project": {
        "experiment_name": "vn_textclf_experiment",
        "output_dir": "outputs/vn_textclf_experiment",
        "seed": 42,
    },
    "data": {
        "train_file": None,
        "valid_file": None,
        "test_file": None,
        "input_file": None,
        "split_column": None,
        "split_values": {"train": "train", "valid": "valid", "test": "test"},
        "text_column": "text",
        "label_column": "label",
        "delimiter": ",",
        "encoding": "utf-8",
        "val_size": 0.1,
        "test_size": 0.1,
        "stratify": True,
        "max_train_samples": None,
        "max_valid_samples": None,
        "max_test_samples": None,
        "label_list": None,
    },
    "preprocessing": {
        "normalize_unicode": True,
        "lowercase": False,
        "remove_urls": False,
        "collapse_whitespace": True,
        "auto_segment_for_phobert": False,
        "segmenter": "none",
        "vncorenlp_dir": None,
    },
    "model": {
        "model_name": "vinai/phobert-base-v2",
        "max_length": 256,
        "use_fast_tokenizer": False,
        "peft_method": "lora",
        "gradient_checkpointing": False,
        "lora": {
            "r": 8,
            "alpha": 16,
            "dropout": 0.1,
            "bias": "none",
            "target_modules": "auto",
        },
    },
    "training": {
        "learning_rate": 2e-4,
        "weight_decay": 0.01,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 16,
        "gradient_accumulation_steps": 1,
        "num_train_epochs": 5,
        "warmup_ratio": 0.1,
        "lr_scheduler_type": "linear",
        "logging_steps": 10,
        "evaluation_strategy": "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "load_best_model_at_end": True,
        "early_stopping_patience": 2,
        "early_stopping_threshold": 0.0,
        "fp16": False,
        "bf16": False,
        "report_to": "none",
        "max_grad_norm": 1.0,
        "dataloader_num_workers": 0,
        "use_class_weights": False,
    },
    "predict": {
        "batch_size": 16,
        "top_k": 3,
    },
}


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _path_or_none(value: Any) -> str | None:
    if value in (None, "", "null"):
        return None
    return str(value)


def _infer_base_dir(config_path: Path) -> Path:
    if config_path.parent.name == "configs":
        return config_path.parent.parent.resolve()
    return config_path.parent.resolve()


def _resolve_path(value: str | None, base_dir: Path) -> str | None:
    if value is None:
        return None
    candidate = Path(value)
    if candidate.is_absolute():
        return str(candidate)
    return str((base_dir / candidate).resolve())


def normalize_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = deepcopy(cfg)

    data = cfg["data"]
    for key in ("train_file", "valid_file", "test_file", "input_file"):
        data[key] = _path_or_none(data.get(key))

    preprocessing = cfg["preprocessing"]
    preprocessing["segmenter"] = str(preprocessing.get("segmenter", "none")).lower()
    if preprocessing["segmenter"] == "null":
        preprocessing["segmenter"] = "none"
    preprocessing["vncorenlp_dir"] = _path_or_none(preprocessing.get("vncorenlp_dir"))

    model = cfg["model"]
    model["peft_method"] = str(model.get("peft_method", "lora")).lower()

    report_to = cfg["training"].get("report_to", "none")
    if report_to is None:
        cfg["training"]["report_to"] = "none"

    if not cfg["project"].get("output_dir"):
        exp_name = cfg["project"].get("experiment_name", "vn_textclf_experiment")
        cfg["project"]["output_dir"] = f"outputs/{exp_name}"

    return cfg


def validate_config(cfg: Dict[str, Any]) -> None:
    data = cfg["data"]
    model = cfg["model"]
    training = cfg["training"]

    has_explicit_splits = bool(data.get("train_file"))
    has_input_file = bool(data.get("input_file"))

    if not has_explicit_splits and not has_input_file:
        raise ValueError(
            "Config must define either data.train_file (with optional valid/test files) "
            "or data.input_file."
        )

    if model["peft_method"] not in {"none", "lora"}:
        raise ValueError("model.peft_method must be either 'none' or 'lora'.")

    if float(data.get("val_size", 0.1)) < 0 or float(data.get("test_size", 0.1)) < 0:
        raise ValueError("data.val_size and data.test_size must be non-negative.")

    if float(data.get("val_size", 0.1)) + float(data.get("test_size", 0.1)) >= 1.0 and not has_explicit_splits:
        raise ValueError("For automatic splitting, val_size + test_size must be < 1.0.")

    if int(training.get("num_train_epochs", 1)) <= 0:
        raise ValueError("training.num_train_epochs must be > 0.")

    if int(cfg["model"].get("max_length", 1)) <= 0:
        raise ValueError("model.max_length must be > 0.")


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    cfg = deep_merge(DEFAULT_CONFIG, loaded)
    cfg = normalize_config(cfg)

    base_dir = _infer_base_dir(path)
    data = cfg["data"]
    for key in ("train_file", "valid_file", "test_file", "input_file"):
        data[key] = _resolve_path(data.get(key), base_dir)

    cfg["project"]["output_dir"] = _resolve_path(cfg["project"]["output_dir"], base_dir) or cfg["project"]["output_dir"]
    cfg["preprocessing"]["vncorenlp_dir"] = _resolve_path(cfg["preprocessing"].get("vncorenlp_dir"), base_dir)

    validate_config(cfg)
    return cfg


def save_config(cfg: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def get_output_dir(cfg: Dict[str, Any]) -> Path:
    return Path(cfg["project"]["output_dir"])


def copy_and_override(cfg: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    return deep_merge(cfg, updates)
