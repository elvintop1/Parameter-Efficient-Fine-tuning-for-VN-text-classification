from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from vn_peft_textclf.config import copy_and_override, get_output_dir, load_config, save_config
from vn_peft_textclf.utils import ensure_dir, load_json


def parse_args():
    parser = argparse.ArgumentParser(description="Run a LoRA rank sweep for Vietnamese text classification.")
    parser.add_argument("--config", required=True, help="Base YAML config.")
    parser.add_argument("--ranks", nargs="+", type=int, required=True, help="List of LoRA ranks to evaluate.")
    return parser.parse_args()


def main():
    args = parse_args()
    base_cfg = load_config(args.config)

    root_output_dir = get_output_dir(base_cfg)
    sweep_config_dir = ensure_dir(root_output_dir / "sweep_configs")
    summary_rows = []

    for rank in args.ranks:
        exp_name = f"{base_cfg['project']['experiment_name']}_r{rank}"
        exp_output_dir = root_output_dir.parent / exp_name
        cfg = copy_and_override(
            base_cfg,
            {
                "project": {
                    "experiment_name": exp_name,
                    "output_dir": str(exp_output_dir),
                },
                "model": {"lora": {"r": int(rank)}},
            },
        )
        cfg_path = sweep_config_dir / f"{exp_name}.yaml"
        save_config(cfg, cfg_path)

        subprocess.run(
            [sys.executable, "scripts/train.py", "--config", str(cfg_path)],
            check=True,
        )

        metrics_path = exp_output_dir / "reports" / "test_metrics.json"
        if metrics_path.exists():
            metrics = load_json(metrics_path)
            metrics["experiment_name"] = exp_name
            metrics["rank"] = rank
            summary_rows.append(metrics)

    if summary_rows:
        summary_df = pd.DataFrame(summary_rows).sort_values(by="rank")
        summary_path = root_output_dir / "sweep_summary.csv"
        summary_df.to_csv(summary_path, index=False, encoding="utf-8")
        print(summary_df.to_string(index=False))
        print(f"Saved sweep summary to: {summary_path}")
    else:
        print("Sweep finished, but no test_metrics.json files were found.")


if __name__ == "__main__":
    main()
