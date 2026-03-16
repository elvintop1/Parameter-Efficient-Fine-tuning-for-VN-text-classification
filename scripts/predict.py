from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import argparse

from vn_peft_textclf.config import load_config
from vn_peft_textclf.inference import (
    build_prediction_dataset_from_file,
    build_prediction_dataset_from_texts,
    predict_logits,
)
from vn_peft_textclf.metrics import save_prediction_artifacts
from vn_peft_textclf.modeling import load_trained_model
from vn_peft_textclf.utils import configure_logging, load_json, pick_device


def parse_args():
    parser = argparse.ArgumentParser(description="Predict Vietnamese text labels with a trained PEFT model.")
    parser.add_argument("--experiment-dir", required=True, help="Path to experiment output directory.")
    parser.add_argument(
        "--input-file",
        default=None,
        help="Optional file containing a text column.",
    )
    parser.add_argument(
        "--text",
        action="append",
        default=None,
        help="Raw text to classify. Can be passed multiple times.",
    )
    parser.add_argument(
        "--output-file",
        default=None,
        help="Optional prediction output file (.csv or .json).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional device override, e.g. cpu or cuda.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    configure_logging()

    if not args.input_file and not args.text:
        raise ValueError("Provide either --input-file or at least one --text value.")

    experiment_dir = Path(args.experiment_dir)
    cfg = load_config(experiment_dir / "resolved_config.yaml")
    classes = load_json(experiment_dir / "label_mapping.json")["classes"]
    device = pick_device(args.device)

    model, tokenizer = load_trained_model(experiment_dir=experiment_dir, cfg=cfg, classes=classes, device=device)

    if args.input_file:
        df, dataset = build_prediction_dataset_from_file(
            input_file=args.input_file,
            cfg=cfg,
            tokenizer=tokenizer,
        )
        default_output = experiment_dir / "reports" / f"predictions_{Path(args.input_file).stem}.csv"
    else:
        df, dataset = build_prediction_dataset_from_texts(
            texts=args.text,
            cfg=cfg,
            tokenizer=tokenizer,
        )
        default_output = experiment_dir / "reports" / "predictions_manual_texts.csv"

    logits = predict_logits(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        batch_size=int(cfg["predict"]["batch_size"]),
        device=str(device),
    )

    output_file = Path(args.output_file) if args.output_file else default_output
    pred_df = save_prediction_artifacts(
        output_path=output_file,
        source_df=df,
        logits=logits,
        classes=classes,
        text_column=cfg["data"]["text_column"],
    )

    print(pred_df[["predicted_label", "confidence"]].to_string(index=False))
    print(f"Saved predictions to: {output_file}")


if __name__ == "__main__":
    main()
