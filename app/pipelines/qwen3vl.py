"""Pipeline — Qwen3-VL-Embedding (unified multimodal embeddings).

Qwen3-VL-Embedding maps text, images, and video into a single shared vector
space, so we use it CLIP-style: each 1-FPS frame is embedded as an image
"document", each search string is embedded as a "query" (with a retrieval
instruction), and ranking is cosine similarity — exactly the contract the rest
of the workbench expects.

Two sizes are registered for the head-to-head against PE-Core:
  - Qwen3-VL-Embedding-2B  → 2048-dim
  - Qwen3-VL-Embedding-8B  → 4096-dim

Both are the *contrastively fine-tuned* embedding checkpoints (not the base
Qwen3-VL generative model), loaded through sentence-transformers, which is the
same path used for the Jina v4 pipelines.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from app.pipelines.base import BaseEmbeddingPipeline, EmbeddingResult
from app.pipelines.registry import get_shared_model, register

# Query-side task instruction for asymmetric retrieval (text query → frame docs).
# Frames are embedded with the model's default "Represent the user's input."
# system wrap; only the query carries the retrieval instruction.
QUERY_INSTRUCTION = "Retrieve images or text relevant to the user's query."


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalize (cosine-ready). Safe if vectors are already unit."""
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.clip(norms, 1e-12, None)


class _Qwen3VLEmbeddingBase(BaseEmbeddingPipeline):
    """Shared implementation for the 2B and 8B Qwen3-VL-Embedding checkpoints."""

    MODEL_ID: str = ""  # set by subclass
    BATCH_SIZE: int = 8

    def _load_model(self) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        # One resident model per checkpoint+device, shared across calls.
        cache_key = f"st:{self.MODEL_ID}:{self.device}"

        def _loader() -> SentenceTransformer:
            print(f"[{self.name}] Loading {self.MODEL_ID} via sentence-transformers …")
            return SentenceTransformer(
                self.MODEL_ID,
                device=self.device,
                trust_remote_code=True,
                model_kwargs={"torch_dtype": torch.float16},
            )

        self._model = get_shared_model(cache_key, _loader)
        print(f"[{self.name}] Ready on {self.device}")

    def embed_frames(
        self, frame_paths: List[Path], timestamps: List[float]
    ) -> List[EmbeddingResult]:
        self.ensure_loaded()
        results: List[EmbeddingResult] = []
        total = len(frame_paths)

        for i in range(0, total, self.BATCH_SIZE):
            batch_paths = frame_paths[i : i + self.BATCH_SIZE]
            batch_ts = timestamps[i : i + self.BATCH_SIZE]

            documents = [{"image": str(Path(p).resolve())} for p in batch_paths]
            embeddings = self._model.encode(documents, batch_size=self.BATCH_SIZE)
            embeddings = _l2_normalize(np.asarray(embeddings, dtype=np.float32))

            for ts, emb in zip(batch_ts, embeddings):
                results.append(EmbeddingResult(ts, ts + 1.0, emb))

            print(f"        {min(i + self.BATCH_SIZE, total)}/{total}", end="\r", flush=True)

        print(flush=True)
        return results

    def embed_text(self, text: str) -> np.ndarray:
        self.ensure_loaded()
        emb = self._model.encode([text], prompt=QUERY_INSTRUCTION)
        emb = _l2_normalize(np.asarray(emb, dtype=np.float32))
        return emb[0]

    def unload(self) -> None:
        self._model = None
        self._loaded = False


@register
class Qwen3VLEmbedding2B(_Qwen3VLEmbeddingBase):
    name = "qwen3vl_2b"
    display_name = "Qwen3-VL-Embedding 2B"
    MODEL_ID = "Qwen/Qwen3-VL-Embedding-2B"
    BATCH_SIZE = 8


@register
class Qwen3VLEmbedding8B(_Qwen3VLEmbeddingBase):
    name = "qwen3vl_8b"
    display_name = "Qwen3-VL-Embedding 8B"
    MODEL_ID = "Qwen/Qwen3-VL-Embedding-8B"
    BATCH_SIZE = 4
