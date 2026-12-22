"""Neural Arabic Markings Engine (tashkeel-nano-1p1m ONNX, CPU-only, zero PyTorch).

Runs the 1.08M-parameter bidirectional character Transformer (`models/model.onnx`)
from `github.com/ahmadmhmdsy/tashkeel-nano` / `ahmadsy/tashkeel-nano-1p1m`
using overlapping centered windows (window=256, stride=128) and Unicode NFC output.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import List, Optional

import numpy as np
import onnxruntime as ort

from tashkeel_nano.labels import marks_for_label
from tashkeel_nano.passthrough import is_arabic_base
from tashkeel_nano.tokenizer import encode

DEFAULT_ONNX_PATH = Path(__file__).resolve().parent / "models" / "model.onnx"
MARK_RANGES = ((0x064B, 0x0652), (0x0670, 0x0670), (0x0653, 0x065F), (0x06D6, 0x06ED))


def strip_marks(text: str) -> str:
    """Drop existing Arabic combining marks and NFC-normalize."""
    return unicodedata.normalize(
        "NFC",
        "".join(ch for ch in text if not any(lo <= ord(ch) <= hi for lo, hi in MARK_RANGES)),
    )


def _window_starts(n: int, window: int, stride: int) -> List[int]:
    if n <= window:
        return [0]
    starts = list(range(0, n - window + 1, stride))
    last = n - window
    if starts[-1] != last:
        starts.append(last)
    return starts


class ArabicMarkingsNeural:
    """High-accuracy ONNX character Transformer diacritizer."""

    def __init__(self, model_path: Optional[Path] = None, ctx: int = 256) -> None:
        self.model_path = Path(model_path or DEFAULT_ONNX_PATH)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")
        self.ctx = ctx
        self.session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def diacritize(self, text: str) -> str:
        """Add full Arabic diacritics (Fatha, Damma, Kasra, Sukun, Shadda, Tanwin)."""
        bare = strip_marks(text)
        if not bare.strip():
            return text
        n = len(bare)
        stride = max(1, self.ctx // 2)
        votes: List[List[tuple]] = [[] for _ in range(n)]

        for s in _window_starts(n, self.ctx, stride):
            e = min(s + self.ctx, n)
            piece = bare[s:e]
            ids = np.array([encode(piece)], dtype=np.int64)
            logits = self.session.run(None, {self.input_name: ids})[0]
            pred = logits.argmax(axis=-1)[0].tolist()
            center = (s + e - 1) / 2.0
            for wi in range(len(piece)):
                votes[s + wi].append((marks_for_label(pred[wi]), center))

        out: List[str] = []
        for pos, ch in enumerate(bare):
            out.append(ch)
            if not is_arabic_base(ch):
                continue
            cands = votes[pos]
            if not cands:
                continue
            best_mark = min(cands, key=lambda cm: (abs(pos - cm[1]), cm[0]))[0]
            out.append(best_mark)
        return unicodedata.normalize("NFC", "".join(out))
