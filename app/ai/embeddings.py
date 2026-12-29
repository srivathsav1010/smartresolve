"""Text -> vector, for duplicate detection (and, in Module 4, knowledge-base search).

Two engines:
  * TransformerEmbedder : sentence-transformers/all-MiniLM-L6-v2 run with the `transformers`
                          library already installed for sentiment (about 90 MB download).
  * HashingEmbedder     : word/phrase hashing, needs no download. It only matches shared words,
                          not meaning, so it is a fallback (and is used by the tests).

All vectors are unit length, so cosine similarity = dot product.
"""
import logging
import os
import re

import numpy as np

from app.config import EMBEDDING_MODEL_NAME

logger = logging.getLogger(__name__)

_WORD = re.compile(r"[a-z0-9']+")
_STOP = {
    "the", "a", "an", "is", "are", "was", "were", "to", "of", "and", "or", "in", "on", "for", "my",
    "i", "it", "this", "that", "with", "me", "you", "we", "be", "have", "has", "had", "at", "as",
    "please", "can", "could", "would", "your", "our",
}


class HashingEmbedder:
    name = "hashing-v1"
    kind = "hashing"
    dim = 2048

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = [w for w in _WORD.findall((text or "").lower()) if w not in _STOP]
            grams = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
            for g in grams:
                # Python's hash() changes between runs, so use a stable hash.
                h = 2166136261
                for ch in g.encode("utf-8"):
                    h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
                out[row, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class TransformerEmbedder:
    kind = "embedding"

    def __init__(self, model_name: str | None = None, loader=None):
        self.model_name = model_name or os.getenv("SMARTRESOLVE_EMBEDDING_MODEL", EMBEDDING_MODEL_NAME)
        self.name = self.model_name.split("/")[-1]
        if loader is None:
            loader = _load_hf
        self._tokenizer, self._model = loader(self.model_name)
        self.dim = None

    def encode(self, texts: list[str]) -> np.ndarray:
        import torch

        batch = self._tokenizer(
            [t or "" for t in texts], padding=True, truncation=True, max_length=256, return_tensors="pt"
        )
        with torch.no_grad():
            hidden = self._model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)  # mean pooling
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        arr = pooled.cpu().numpy().astype(np.float32, copy=False)
        self.dim = arr.shape[1]
        return arr


def _load_hf(model_name: str):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    return tokenizer, model


_service = None


def get_embedder():
    """Cached engine. Backend: env SMARTRESOLVE_EMBEDDING_BACKEND = auto (default) | transformer | hashing."""
    global _service
    if _service is not None:
        return _service
    backend = os.getenv("SMARTRESOLVE_EMBEDDING_BACKEND", "auto").lower()
    if backend == "hashing":
        _service = HashingEmbedder()
    elif backend == "transformer":
        _service = TransformerEmbedder()
    else:
        try:
            _service = TransformerEmbedder()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Embedding model unavailable (%s). Using the hashing fallback.", exc)
            _service = HashingEmbedder()
    logger.info("Embedding engine: %s", _service.name)
    return _service


def reset_embedder() -> None:
    global _service
    _service = None
