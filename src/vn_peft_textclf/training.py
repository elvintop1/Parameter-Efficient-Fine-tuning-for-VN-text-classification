from __future__ import annotations

import inspect
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from .utils import trainer_argument_name


class WeightedTrainer(Trainer):
    def __init__(self, class_weights: Optional[torch.Tensor] = None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss_fct = torch.nn.CrossEntropyLoss(weight=weight)
        loss = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
        if return_outputs:
            return loss, outputs
        return loss


def build_class_weights(encoded_labels: list[int], num_classes: int) -> torch.Tensor:
    classes = np.arange(num_classes)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=np.array(encoded_labels))
    return torch.tensor(weights, dtype=torch.float32)


def build_training_arguments(cfg: dict, trainer_output_dir: str | Path, has_eval_dataset: bool = True) -> TrainingArguments:
    training_cfg = cfg["training"]
    kwargs = {
        "output_dir": str(trainer_output_dir),
        "learning_rate": float(training_cfg["learning_rate"]),
        "per_device_train_batch_size": int(training_cfg["per_device_train_batch_size"]),
        "per_device_eval_batch_size": int(training_cfg["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": int(training_cfg["gradient_accumulation_steps"]),
        "num_train_epochs": float(training_cfg["num_train_epochs"]),
        "weight_decay": float(training_cfg["weight_decay"]),
        "warmup_ratio": float(training_cfg["warmup_ratio"]),
        "lr_scheduler_type": training_cfg["lr_scheduler_type"],
        "logging_steps": int(training_cfg["logging_steps"]),
        "save_total_limit": int(training_cfg["save_total_limit"]),
        "load_best_model_at_end": bool(training_cfg["load_best_model_at_end"]),
        "metric_for_best_model": training_cfg["metric_for_best_model"],
        "greater_is_better": bool(training_cfg["greater_is_better"]),
        "fp16": bool(training_cfg["fp16"]),
        "bf16": bool(training_cfg["bf16"]),
        "max_grad_norm": float(training_cfg["max_grad_norm"]),
        "dataloader_num_workers": int(training_cfg["dataloader_num_workers"]),
        "overwrite_output_dir": True,
    }

    report_to = training_cfg.get("report_to", "none")
    if report_to == "none":
        kwargs["report_to"] = []
    elif isinstance(report_to, list):
        kwargs["report_to"] = report_to
    else:
        kwargs["report_to"] = [report_to]

    eval_arg_name = trainer_argument_name("eval_strategy", "evaluation_strategy", target_cls=TrainingArguments)
    kwargs[eval_arg_name] = training_cfg["evaluation_strategy"] if has_eval_dataset else "no"

    save_arg_name = trainer_argument_name("save_strategy", target_cls=TrainingArguments)
    kwargs[save_arg_name] = training_cfg["save_strategy"]

    if not has_eval_dataset:
        kwargs["load_best_model_at_end"] = False
        kwargs["metric_for_best_model"] = None

    if "logging_strategy" in inspect.signature(TrainingArguments.__init__).parameters:
        kwargs["logging_strategy"] = "steps"

    return TrainingArguments(**kwargs)


def build_trainer(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    compute_metrics_fn,
    cfg: dict,
    trainer_output_dir: str | Path,
    class_weights: Optional[torch.Tensor] = None,
):
    training_args = build_training_arguments(
        cfg,
        trainer_output_dir=trainer_output_dir,
        has_eval_dataset=eval_dataset is not None,
    )
    pad_to_multiple_of = 8 if torch.cuda.is_available() else None
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer, pad_to_multiple_of=pad_to_multiple_of)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics_fn,
    }

    trainer_signature = inspect.signature(Trainer.__init__).parameters
    if "tokenizer" in trainer_signature:
        trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in trainer_signature:
        trainer_kwargs["processing_class"] = tokenizer

    callbacks = []
    if eval_dataset is not None and int(cfg["training"].get("early_stopping_patience", 0)) > 0:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=int(cfg["training"]["early_stopping_patience"]),
                early_stopping_threshold=float(cfg["training"]["early_stopping_threshold"]),
            )
        )
    trainer_kwargs["callbacks"] = callbacks

    if class_weights is not None:
        return WeightedTrainer(class_weights=class_weights, **trainer_kwargs)
    return Trainer(**trainer_kwargs)
