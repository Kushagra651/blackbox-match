"""FastAPI service for BlackBox Match."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.matcher import HybridRoyaltyMatcher

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

app = FastAPI(title="BlackBox Match API", version="0.1.0")

_matcher: HybridRoyaltyMatcher | None = None


def get_matcher() -> HybridRoyaltyMatcher:
    global _matcher
    if _matcher is None:
        catalog_path = DATA_DIR / "catalog.json"
        if not catalog_path.exists():
            raise HTTPException(status_code=503, detail="Catalog not initialized. Run src/data_gen.py first.")
        catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
        _matcher = HybridRoyaltyMatcher(catalog)
    return _matcher


class CueSheetQuery(BaseModel):
    raw_title: str = Field(..., min_length=1)
    raw_artist: str = Field(..., min_length=1)
    raw_isrc: str = ""
    top_k: int = Field(default=5, ge=1, le=20)


class BatchCueRequest(BaseModel):
    records: list[CueSheetQuery]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/match")
def match_single(query: CueSheetQuery) -> dict[str, Any]:
    matcher = get_matcher()
    return matcher.match(query.raw_title, query.raw_artist, query.raw_isrc, top_k=query.top_k)


@app.post("/batch-match")
def match_batch(req: BatchCueRequest) -> dict[str, Any]:
    matcher = get_matcher()
    results = [
        matcher.match(r.raw_title, r.raw_artist, r.raw_isrc, top_k=r.top_k)
        for r in req.records
    ]
    return {"count": len(results), "results": results}


@app.get("/metrics")
def get_metrics() -> dict[str, Any]:
    report_path = DATA_DIR / "eval_report.json"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation report not found. Run src/evaluate.py.")
    return json.loads(report_path.read_text(encoding="utf-8"))
