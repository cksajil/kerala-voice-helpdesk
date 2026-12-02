"""Optional cross-encoder re-ranker for the retriever's candidates (v1.1, Phase 1).

Off by default. HELPDESK_RERANK=<Hugging Face model id> turns it on; HELPDESK_RERANK_K (default 10) is how
many BM25 candidates it re-orders. Only the order of those candidates changes: the service filter, facet
boost and tier boost that chose them stay as they are.

Plain transformers + torch (both already on the Space; transformers stays at 4.46.3). Not in the Docker API
image (no torch there): with the flag set and torch missing, the retriever warns and keeps BM25 order.
HELPDESK_RERANK_THREADS caps torch's CPU threads (default 2, like the rest of the stack).
"""
from __future__ import annotations

import os
import time

MODEL = os.getenv("HELPDESK_RERANK", "")
K = int(os.getenv("HELPDESK_RERANK_K", "10"))
MAX_LEN = int(os.getenv("HELPDESK_RERANK_MAXLEN", "512"))


class CrossEncoder:
    def __init__(self, model_id: str, threads: int | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.set_num_threads(threads or int(os.getenv("HELPDESK_RERANK_THREADS", "2")))
        t = time.perf_counter()
        # gte-multilingual-reranker ships its own model class; the others are standard architectures
        remote = "gte-multilingual" in model_id
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=remote)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, trust_remote_code=remote, torch_dtype=torch.float32).eval()
        self.torch = torch
        self.model_id = model_id
        self.load_s = time.perf_counter() - t

    def scores(self, query: str, passages: list[str], batch: int = 8) -> list[float]:
        out: list[float] = []
        with self.torch.inference_mode():
            for i in range(0, len(passages), batch):
                enc = self.tok([query] * len(passages[i:i + batch]), passages[i:i + batch], padding=True,
                               truncation="only_second", max_length=MAX_LEN, return_tensors="pt")
                logits = self.model(**enc).logits
                out += (logits[:, 0] if logits.shape[-1] == 1 else logits[:, -1]).float().tolist()
        return out


_model: CrossEncoder | None = None
_failed = False


def get() -> CrossEncoder | None:
    """The shared re-ranker, loaded on first use; None when off or unavailable."""
    global _model, _failed
    if not MODEL or _failed:
        return None
    if _model is None:
        try:
            _model = CrossEncoder(MODEL)
        except Exception as e:  # missing torch, no network for the download, unknown model id
            import warnings
            warnings.warn(f"re-ranker {MODEL} disabled, keeping BM25 order: {type(e).__name__}: {e}")
            _failed = True
            return None
    return _model


def passage_text(doc: dict) -> str:
    return f"{doc['title']}. {doc['text']}"
