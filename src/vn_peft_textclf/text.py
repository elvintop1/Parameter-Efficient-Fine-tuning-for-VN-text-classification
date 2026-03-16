from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path
from typing import Callable, Iterable, List

from tqdm import tqdm


LOGGER = logging.getLogger(__name__)

URL_RE = re.compile(r"https?://\S+|www\.\S+")
WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(
    text: str,
    normalize_unicode: bool = True,
    lowercase: bool = False,
    remove_urls: bool = False,
    collapse_whitespace: bool = True,
) -> str:
    if text is None:
        text = ""
    text = str(text)
    if normalize_unicode:
        text = unicodedata.normalize("NFKC", text)
    if remove_urls:
        text = URL_RE.sub(" ", text)
    if collapse_whitespace:
        text = WHITESPACE_RE.sub(" ", text)
    text = text.strip()
    if lowercase:
        text = text.lower()
    return text


class VietnameseWordSegmenter:
    def __init__(self, save_dir: str | Path):
        try:
            import py_vncorenlp
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError(
                "py_vncorenlp is not installed. Install requirements-phobert.txt "
                "or disable segmentation in the config."
            ) from exc

        self.save_dir = str(save_dir)
        self.segmenter = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=self.save_dir)

    def __call__(self, text: str) -> str:
        segments = self.segmenter.word_segment(text)
        if isinstance(segments, list):
            return " ".join(segments)
        return str(segments)


def build_text_preprocessor(config: dict, model_name: str) -> Callable[[str], str]:
    normalize_unicode = bool(config.get("normalize_unicode", True))
    lowercase = bool(config.get("lowercase", False))
    remove_urls = bool(config.get("remove_urls", False))
    collapse_whitespace = bool(config.get("collapse_whitespace", True))

    use_segmenter = False
    if config.get("segmenter", "none") == "vncorenlp":
        use_segmenter = True
    elif bool(config.get("auto_segment_for_phobert", False)) and "phobert" in model_name.lower():
        use_segmenter = True

    segmenter = None
    if use_segmenter:
        save_dir = config.get("vncorenlp_dir")
        if not save_dir:
            raise ValueError(
                "Segmentation is enabled but preprocessing.vncorenlp_dir is not set."
            )
        LOGGER.info("Loading VNCoreNLP segmenter from %s", save_dir)
        segmenter = VietnameseWordSegmenter(save_dir=save_dir)

    def preprocess(text: str) -> str:
        output = normalize_text(
            text,
            normalize_unicode=normalize_unicode,
            lowercase=lowercase,
            remove_urls=remove_urls,
            collapse_whitespace=collapse_whitespace,
        )
        if segmenter is not None:
            output = segmenter(output)
        return output

    return preprocess


def preprocess_texts(
    texts: Iterable[str],
    preprocess_fn: Callable[[str], str],
    desc: str | None = None,
) -> List[str]:
    processed: List[str] = []
    iterator = tqdm(list(texts), desc=desc, leave=False)
    for text in iterator:
        processed.append(preprocess_fn(text))
    return processed
