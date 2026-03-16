from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import argparse


def parse_args():
    parser = argparse.ArgumentParser(description="Download VNCoreNLP word segmentation assets.")
    parser.add_argument("--output-dir", required=True, help="Directory to store VNCoreNLP assets.")
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        import py_vncorenlp
    except ImportError as exc:
        raise ImportError(
            "py_vncorenlp is not installed. Install requirements-phobert.txt first."
        ) from exc

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    py_vncorenlp.download_model(save_dir=str(output_dir))
    print(f"Downloaded VNCoreNLP assets to: {output_dir}")


if __name__ == "__main__":
    main()
