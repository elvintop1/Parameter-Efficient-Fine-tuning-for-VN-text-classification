# Parameter-Efficient Fine-tuning for Vietnamese Text Classification

This repository is a full project template for a **research-style Vietnamese text classification study** built around **PEFT (LoRA)** on Hugging Face Transformers.

It is designed so you can:
- fine-tune a Vietnamese encoder such as `vinai/phobert-base-v2`,
- compare **LoRA vs full fine-tuning**,
- run **rank sweeps / ablations**,
- evaluate with **accuracy, macro-F1, weighted-F1, per-class report, confusion matrix**,
- and export predictions for error analysis.

## What is included

- full training pipeline
- evaluation script
- inference / prediction script
- rank sweep script for LoRA ablations
- optional **VNCoreNLP** setup script for PhoBERT word segmentation
- sample Vietnamese dataset files
- YAML-based experiment configs

## Recommended experimental framing

A clean research framing for this project is:

> How close can parameter-efficient fine-tuning (LoRA) get to full fine-tuning on Vietnamese text classification, while using far fewer trainable parameters?

Suggested comparisons:
1. Full fine-tuning on PhoBERT
2. LoRA with different ranks: `r = 4, 8, 16, 32`
3. Different target modules if needed
4. Macro-F1 and error analysis on minority classes

## Project structure

```text
vn_peft_textclf_full_source/
├── configs/
│   ├── phobert_lora.yaml
│   ├── phobert_lora_segmented.yaml
│   ├── phobert_full_ft.yaml
│   └── xlmr_lora.yaml
├── data/
│   └── sample/
│       ├── train.csv
│       ├── valid.csv
│       └── test.csv
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── run_rank_sweep.py
│   └── setup_vncorenlp.py
├── src/
│   └── vn_peft_textclf/
│       ├── __init__.py
│       ├── config.py
│       ├── utils.py
│       ├── text.py
│       ├── data.py
│       ├── modeling.py
│       ├── metrics.py
│       ├── training.py
│       └── inference.py
├── requirements.txt
├── requirements-phobert.txt
├── pyproject.toml
└── README.md
```

## Installation

Base install:

```bash
pip install -r requirements.txt
```

If you use **PhoBERT on raw Vietnamese text**, also install the optional segmenter dependency:

```bash
pip install -r requirements-phobert.txt
```

## PhoBERT note

PhoBERT is strong for Vietnamese, but its model card states that **input text should already be word-segmented**. If your data is raw text, enable the optional VNCoreNLP segmentation in the config and download the segmenter first.

Download VNCoreNLP assets:

```bash
python scripts/setup_vncorenlp.py --output-dir .cache/vncorenlp
```

Then set in the config:

```yaml
preprocessing:
  auto_segment_for_phobert: true
  segmenter: vncorenlp
  vncorenlp_dir: .cache/vncorenlp
```

If your dataset is already segmented, keep segmentation disabled.

## Dataset format

Expected columns:

```csv
text,label
"dịch vụ rất tốt",positive
"món ăn quá tệ",negative
```

Supported inputs:
- separate train / valid / test files
- one combined file with a `split` column
- one combined file without a split column, in which case the script makes a stratified split

## Quick start

### 1) Train with LoRA

```bash
python scripts/train.py --config configs/phobert_lora.yaml
```

### 2) Evaluate a trained experiment

```bash
python scripts/evaluate.py --experiment-dir outputs/phobert_lora_vn_textcls --split test
```

### 3) Predict new texts

```bash
python scripts/predict.py \
  --experiment-dir outputs/phobert_lora_vn_textcls \
  --text "Bài báo này viết rất rõ ràng" \
  --text "Tôi không hài lòng với dịch vụ"
```

### 4) Run a LoRA rank sweep

```bash
python scripts/run_rank_sweep.py --config configs/phobert_lora.yaml --ranks 4 8 16 32
```

## Output artifacts

Each experiment writes to `project.output_dir`, for example:

```text
outputs/phobert_lora_vn_textcls/
├── resolved_config.yaml
├── label_mapping.json
├── trainable_params.json
├── best_model/
├── trainer/
├── reports/
│   ├── valid_metrics.json
│   ├── test_metrics.json
│   ├── valid_classification_report.json
│   ├── test_classification_report.json
│   ├── valid_confusion_matrix.csv
│   ├── valid_confusion_matrix.png
│   ├── test_confusion_matrix.csv
│   ├── test_confusion_matrix.png
│   ├── valid_predictions.csv
│   └── test_predictions.csv
└── sweep_summary.csv
```

## Notes for a stronger CV / report

When you have real results, add:
- trainable parameter ratio
- macro-F1 difference between full FT and LoRA
- best LoRA rank
- confusion matrix or class-wise F1
- an error analysis paragraph about Vietnamese slang, abbreviations, or domain mismatch

## Typical extensions

- add multilingual baselines such as XLM-R
- compare PhoBERT with and without word segmentation
- add focal loss for class imbalance
- export the best adapter for a lightweight demo or API
