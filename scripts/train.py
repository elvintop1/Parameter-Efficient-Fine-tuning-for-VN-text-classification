from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import argparse

from vn_peft_textclf.config import get_output_dir, load_config, save_config
from vn_peft_textclf.data import prepare_dataset_bundle
from vn_peft_textclf.metrics import build_compute_metrics, save_evaluation_artifacts
from vn_peft_textclf.modeling import build_model, build_trainable_params_report, load_tokenizer
from vn_peft_textclf.training import build_class_weights, build_trainer
from vn_peft_textclf.utils import configure_logging, ensure_dir, save_json, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(description="Train Vietnamese text classification with LoRA / PEFT.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Optional checkpoint path to resume from.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    configure_logging()

    cfg = load_config(args.config)
    seed_everything(int(cfg["project"]["seed"]))

    output_dir = get_output_dir(cfg)
    trainer_dir = ensure_dir(output_dir / "trainer")
    reports_dir = ensure_dir(output_dir / "reports")
    best_model_dir = ensure_dir(output_dir / "best_model")

    save_config(cfg, output_dir / "resolved_config.yaml")

    tokenizer = load_tokenizer(cfg)
    bundle = prepare_dataset_bundle(cfg, tokenizer=tokenizer)

    save_json({"classes": bundle.classes}, output_dir / "label_mapping.json")

    model = build_model(cfg, classes=bundle.classes)
    trainable_params = build_trainable_params_report(model, cfg)
    save_json(trainable_params, output_dir / "trainable_params.json")

    compute_metrics_fn = build_compute_metrics()

    class_weights = None
    if bool(cfg["training"].get("use_class_weights", False)):
        encoded_train_labels = [bundle.label_to_id[str(x)] for x in bundle.train_df[cfg["data"]["label_column"]].astype(str).tolist()]
        class_weights = build_class_weights(encoded_train_labels, num_classes=len(bundle.classes))

    trainer = build_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=bundle.train_dataset,
        eval_dataset=bundle.valid_dataset,
        compute_metrics_fn=compute_metrics_fn,
        cfg=cfg,
        trainer_output_dir=trainer_dir,
        class_weights=class_weights,
    )

    train_result = trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_state()

    trainer.save_model(best_model_dir)
    tokenizer.save_pretrained(best_model_dir)
    save_json(train_result.metrics, reports_dir / "train_metrics.json")

    if bundle.valid_dataset is not None and bundle.valid_df is not None:
        valid_output = trainer.predict(bundle.valid_dataset, metric_key_prefix="valid")
        save_json(valid_output.metrics, reports_dir / "valid_predict_metrics.json")
        save_evaluation_artifacts(
            output_dir=reports_dir,
            split_name="valid",
            source_df=bundle.valid_df,
            logits=valid_output.predictions,
            label_ids=valid_output.label_ids,
            classes=bundle.classes,
            text_column=cfg["data"]["text_column"],
        )

    if bundle.test_dataset is not None and bundle.test_df is not None:
        test_output = trainer.predict(bundle.test_dataset, metric_key_prefix="test")
        save_json(test_output.metrics, reports_dir / "test_predict_metrics.json")
        save_evaluation_artifacts(
            output_dir=reports_dir,
            split_name="test",
            source_df=bundle.test_df,
            logits=test_output.predictions,
            label_ids=test_output.label_ids,
            classes=bundle.classes,
            text_column=cfg["data"]["text_column"],
        )

    print(f"Training finished. Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
