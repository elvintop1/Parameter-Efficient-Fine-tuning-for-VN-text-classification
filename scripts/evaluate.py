from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import argparse

from vn_peft_textclf.config import load_config
from vn_peft_textclf.data import (
    build_prediction_dataset,
    load_raw_splits,
    prepare_prediction_dataframe,
    read_table,
)
from vn_peft_textclf.inference import predict_logits
from vn_peft_textclf.metrics import save_evaluation_artifacts
from vn_peft_textclf.modeling import load_trained_model
from vn_peft_textclf.utils import configure_logging, load_json, pick_device


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained VN text classification experiment.")
    parser.add_argument("--experiment-dir", required=True, help="Path to experiment output directory.")
    parser.add_argument(
        "--split",
        default="test",
        choices=["train", "valid", "test"],
        help="Which configured split to evaluate if --input-file is not provided.",
    )
    parser.add_argument(
        "--input-file",
        default=None,
        help="Optional external labeled file to evaluate.",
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

    experiment_dir = Path(args.experiment_dir)
    cfg = load_config(experiment_dir / "resolved_config.yaml")
    classes = load_json(experiment_dir / "label_mapping.json")["classes"]
    device = pick_device(args.device)

    model, tokenizer = load_trained_model(experiment_dir=experiment_dir, cfg=cfg, classes=classes, device=device)

    if args.input_file:
        df = read_table(
            args.input_file,
            delimiter=cfg["data"]["delimiter"],
            encoding=cfg["data"]["encoding"],
        )
        df = prepare_prediction_dataframe(df, cfg)
        source_name = Path(args.input_file).stem
    else:
        train_df, valid_df, test_df = load_raw_splits(cfg)
        if args.split == "train":
            df = train_df
        elif args.split == "valid":
            if valid_df is None:
                raise ValueError("No validation split is configured.")
            df = valid_df
        else:
            if test_df is None:
                raise ValueError("No test split is configured.")
            df = test_df
        df = prepare_prediction_dataframe(df, cfg)
        source_name = args.split

    label_col = cfg["data"]["label_column"]
    if label_col not in df.columns:
        raise ValueError(f"Evaluation requires a '{label_col}' column in the input data.")

    label_to_id = {str(label): idx for idx, label in enumerate(classes)}
    label_ids = [label_to_id[str(x)] for x in df[label_col].astype(str).tolist()]

    dataset = build_prediction_dataset(df, tokenizer=tokenizer, max_length=int(cfg["model"]["max_length"]))
    logits = predict_logits(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        batch_size=int(cfg["predict"]["batch_size"]),
        device=str(device),
    )

    reports_dir = experiment_dir / "reports"
    metrics = save_evaluation_artifacts(
        output_dir=reports_dir,
        split_name=f"external_{source_name}" if args.input_file else source_name,
        source_df=df,
        logits=logits,
        label_ids=label_ids,
        classes=classes,
        text_column=cfg["data"]["text_column"],
    )
    print(metrics)


if __name__ == "__main__":
    main()
