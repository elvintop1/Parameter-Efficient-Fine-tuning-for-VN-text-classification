from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Sequence

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .utils import count_trainable_parameters, load_json


LOGGER = logging.getLogger(__name__)

COMMON_CLASSIFIER_HEAD_NAMES = [
    "classifier",
    "classification_head",
    "score",
    "head",
    "heads",
]


def load_tokenizer(cfg: dict):
    return AutoTokenizer.from_pretrained(
        cfg["model"]["model_name"],
        use_fast=bool(cfg["model"].get("use_fast_tokenizer", False)),
    )


def _linear_suffixes(model: torch.nn.Module) -> List[str]:
    suffixes = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            suffixes.append(name.split(".")[-1])
    return sorted(set(suffixes))


def infer_lora_target_modules(model: torch.nn.Module) -> List[str]:
    suffixes = set(_linear_suffixes(model))
    candidate_groups = [
        ["q_proj", "v_proj"],
        ["query", "value"],
        ["query_proj", "value_proj"],
        ["Wqkv"],
        ["c_attn"],
    ]
    for group in candidate_groups:
        matched = [name for name in group if name in suffixes]
        if matched:
            return matched

    attention_suffixes = []
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            suffix = name.split(".")[-1]
            if ("attn" in name.lower() or "attention" in name.lower()) and suffix not in COMMON_CLASSIFIER_HEAD_NAMES:
                attention_suffixes.append(suffix)
    if attention_suffixes:
        deduped = []
        seen = set()
        for item in attention_suffixes:
            if item not in seen:
                seen.add(item)
                deduped.append(item)
        return deduped[:4]

    raise ValueError("Could not infer LoRA target modules automatically. Set model.lora.target_modules explicitly.")


def infer_modules_to_save(model: torch.nn.Module) -> List[str] | None:
    names = set(dict(model.named_modules()).keys())
    found = [name for name in COMMON_CLASSIFIER_HEAD_NAMES if name in names]
    return found or None


def build_model(cfg: dict, classes: Sequence[str]):
    id2label = {idx: str(label) for idx, label in enumerate(classes)}
    label2id = {str(label): idx for idx, label in enumerate(classes)}

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"]["model_name"],
        num_labels=len(classes),
        id2label=id2label,
        label2id=label2id,
        problem_type="single_label_classification",
        ignore_mismatched_sizes=True,
    )

    if bool(cfg["model"].get("gradient_checkpointing", False)):
        model.gradient_checkpointing_enable()

    peft_method = cfg["model"].get("peft_method", "lora").lower()
    if peft_method == "lora":
        lora_cfg = cfg["model"]["lora"]
        target_modules = lora_cfg.get("target_modules", "auto")
        if target_modules == "auto":
            target_modules = infer_lora_target_modules(model)
        elif isinstance(target_modules, str):
            target_modules = [x.strip() for x in target_modules.split(",") if x.strip()]

        modules_to_save = infer_modules_to_save(model)

        LOGGER.info("Using LoRA target modules: %s", target_modules)
        if modules_to_save:
            LOGGER.info("Keeping classification head trainable via modules_to_save=%s", modules_to_save)

        peft_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=int(lora_cfg.get("r", 8)),
            lora_alpha=int(lora_cfg.get("alpha", 16)),
            lora_dropout=float(lora_cfg.get("dropout", 0.1)),
            bias=str(lora_cfg.get("bias", "none")),
            target_modules=target_modules,
            modules_to_save=modules_to_save,
        )
        model = get_peft_model(model, peft_config)
        model._selected_target_modules = list(target_modules)
        model._selected_modules_to_save = list(modules_to_save) if modules_to_save else []
    elif peft_method == "none":
        LOGGER.info("Running full fine-tuning (no PEFT).")
    else:
        raise ValueError(f"Unsupported peft_method={peft_method!r}")

    return model


def build_trainable_params_report(model: torch.nn.Module, cfg: dict) -> Dict[str, object]:
    stats = count_trainable_parameters(model)
    stats["base_model_name"] = cfg["model"]["model_name"]
    stats["peft_method"] = cfg["model"]["peft_method"]
    if cfg["model"]["peft_method"] == "lora":
        stats["lora"] = {
            **cfg["model"]["lora"],
            "resolved_target_modules": getattr(model, "_selected_target_modules", None),
            "resolved_modules_to_save": getattr(model, "_selected_modules_to_save", None),
        }
    return stats


def load_experiment_artifacts(experiment_dir: str | Path) -> Dict[str, object]:
    experiment_dir = Path(experiment_dir)
    resolved_config = load_json(experiment_dir / "label_mapping.json")
    return resolved_config


def load_trained_model(experiment_dir: str | Path, cfg: dict, classes: Sequence[str], device: torch.device):
    experiment_dir = Path(experiment_dir)
    best_model_dir = experiment_dir / "best_model"

    id2label = {idx: str(label) for idx, label in enumerate(classes)}
    label2id = {str(label): idx for idx, label in enumerate(classes)}

    tokenizer_source = best_model_dir if (best_model_dir / "tokenizer_config.json").exists() else cfg["model"]["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        use_fast=bool(cfg["model"].get("use_fast_tokenizer", False)),
    )

    peft_method = cfg["model"].get("peft_method", "lora").lower()
    if peft_method == "none":
        model = AutoModelForSequenceClassification.from_pretrained(best_model_dir)
    else:
        base_model = AutoModelForSequenceClassification.from_pretrained(
            cfg["model"]["model_name"],
            num_labels=len(classes),
            id2label=id2label,
            label2id=label2id,
            problem_type="single_label_classification",
            ignore_mismatched_sizes=True,
        )
        model = PeftModel.from_pretrained(base_model, best_model_dir)

    model.to(device)
    model.eval()
    return model, tokenizer
