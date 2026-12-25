"""Hybrid BM25 + FAISS + RRF metadata matcher with ISRC conflict guardrails."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

VERSION_TAG_RE = re.compile(r"\((radio edit|live|acoustic|remix|remastered|clean|explicit)\)", re.IGNORECASE)
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")


def normalize_text(text: str) -> str:
    """Normalize track/artist text for retrieval while preserving core tokens."""
    cleaned = VERSION_TAG_RE.sub(" ", text or "")
    cleaned = cleaned.lower().replace("&", " ").replace("feat.", " ").replace("ft.", " ")
    cleaned = NON_ALNUM_RE.sub(" ", cleaned)
    return " ".join(cleaned.split())


def tokenize(text: str) -> list[str]:
    return normalize_text(text).split()


@dataclass
class MatchCandidate:
    recording_id: str
    title: str
    artist: str
    isrc: str
    confidence: float
    bm25_score: float
    dense_score: float
    artist_score: float
    isrc_status: str
    rrf_score: float


class HybridRoyaltyMatcher:
    """Combines BM25, FAISS dense embeddings, RRF fusion, and ISRC safety rules."""

    def __init__(
        self,
        catalog: list[dict[str, Any]],
        model_name: str = "all-MiniLM-L6-v2",
        auto_threshold: float = 0.85,
        review_threshold: float = 0.60,
    ) -> None:
        self.catalog = catalog
        self.auto_threshold = auto_threshold
        self.review_threshold = review_threshold
        self.model = SentenceTransformer(model_name)

        self.corpus_texts = [
            f"{rec['title']} {rec['artist']} {' '.join(rec.get('aliases', []))}"
            for rec in catalog
        ]
        self.tokenized_corpus = [tokenize(t) for t in self.corpus_texts]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

        embeddings = self.model.encode(
            [normalize_text(t) for t in self.corpus_texts],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.index.add(self.embeddings)

    def _artist_similarity(self, raw_artist: str, rec: dict[str, Any]) -> float:
        q_norm = normalize_text(raw_artist)
        candidates = [rec["artist"], *rec.get("aliases", [])]
        best = 0.0
        for cand in candidates:
            c_norm = normalize_text(cand)
            if not c_norm:
                continue
            ratio = SequenceMatcher(None, q_norm, c_norm).ratio()
            best = max(best, ratio)
        return best

    def _isrc_check(self, raw_isrc: str, rec_isrc: str) -> tuple[float, str]:
        q = (raw_isrc or "").strip().upper()
        c = (rec_isrc or "").strip().upper()
        if not q or not c:
            return 0.0, "missing"
        if q == c:
            return 1.0, "exact_match"
        return -1.0, "conflict"

    def match(
        self,
        raw_title: str,
        raw_artist: str,
        raw_isrc: str = "",
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Match a single cue-sheet record against the canonical catalog."""
        t0 = time.perf_counter()
        query_str = f"{raw_title} {raw_artist}".strip()
        q_tokens = tokenize(query_str)

        bm25_raw = self.bm25.get_scores(q_tokens)
        bm25_max = float(np.max(bm25_raw)) if len(bm25_raw) and np.max(bm25_raw) > 0 else 1.0
        bm25_ranks = np.argsort(-bm25_raw)[:20]

        q_emb = self.model.encode([normalize_text(query_str)], normalize_embeddings=True, show_progress_bar=False)
        q_emb = np.asarray(q_emb, dtype=np.float32)
        dense_sims, dense_idxs = self.index.search(q_emb, min(20, len(self.catalog)))

        rrf_scores: dict[int, float] = {}
        dense_map: dict[int, float] = {}
        for rank, idx in enumerate(bm25_ranks):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (60 + rank + 1)
        for rank, (idx, sim) in enumerate(zip(dense_idxs[0], dense_sims[0])):
            if idx < 0:
                continue
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (60 + rank + 1)
            dense_map[int(idx)] = float(max(0.0, min(1.0, sim)))

        ranked_idxs = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:top_k]

        candidates: list[MatchCandidate] = []
        for idx in ranked_idxs:
            rec = self.catalog[idx]
            s_bm25 = float(max(0.0, min(1.0, bm25_raw[idx] / bm25_max))) if np.max(bm25_raw) > 0 else 0.0
            s_dense = dense_map.get(idx, float(max(0.0, min(1.0, self.embeddings[idx] @ q_emb[0]))))
            s_artist = self._artist_similarity(raw_artist, rec)
            s_isrc, isrc_status = self._isrc_check(raw_isrc, rec.get("isrc", ""))

            if isrc_status == "missing":
                # Re-normalize weights when ISRC is absent so missing ISRCs can still reach high confidence
                w_bm25, w_dense, w_artist = (0.35, 0.35, 0.20) if np.max(bm25_raw) > 0 else (0.0, 0.60, 0.30)
                total_w = w_bm25 + w_dense + w_artist
                confidence = (w_bm25 * s_bm25 + w_dense * s_dense + w_artist * s_artist) / total_w
            else:
                confidence = 0.35 * s_bm25 + 0.35 * s_dense + 0.20 * s_artist + 0.10 * max(s_isrc, 0.0)
            candidates.append(
                MatchCandidate(
                    recording_id=rec["recording_id"],
                    title=rec["title"],
                    artist=rec["artist"],
                    isrc=rec.get("isrc", ""),
                    confidence=round(confidence, 4),
                    bm25_score=round(s_bm25, 4),
                    dense_score=round(s_dense, 4),
                    artist_score=round(s_artist, 4),
                    isrc_status=isrc_status,
                    rrf_score=round(rrf_scores[idx], 6),
                )
            )

        candidates.sort(key=lambda c: c.confidence, reverse=True)
        best = candidates[0] if candidates else None

        if not best:
            decision = "Unmatched"
            reason = "No catalog candidates retrieved."
        elif best.isrc_status == "conflict":
            decision = "Human review" if best.confidence >= self.review_threshold else "Unmatched"
            reason = "Conflicting ISRC blocked auto-match to prevent wrong payout."
        elif best.confidence >= self.auto_threshold:
            decision = "Auto-match"
            reason = "High hybrid confidence and no identifier conflict."
        elif best.confidence >= self.review_threshold:
            decision = "Human review"
            reason = "Moderate confidence; requires rights-admin verification."
        else:
            decision = "Unmatched"
            reason = "Below minimum confidence threshold."

        latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "decision": decision,
            "reason": reason,
            "latency_ms": latency_ms,
            "best_match": best.__dict__ if best else None,
            "candidates": [c.__dict__ for c in candidates],
        }
