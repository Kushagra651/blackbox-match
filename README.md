# BlackBox Match

Hybrid music metadata matching and royalty recovery prototype inspired by Monetunes. Matches noisy PRO/CMO cue-sheet records (typos, missing or conflicting ISRCs, artist aliases, version tags) against a canonical catalog using BM25 + FAISS (`all-MiniLM-L6-v2`) + Reciprocal Rank Fusion (RRF), with confidence thresholds and ISRC conflict guardrails.

## Held-Out Evaluation (180 noisy cue sheets)
- **Precision@1:** 93.1%
- **Recall@5:** 99.4%
- **Auto-Match Precision:** 95.5%
- **Avg Latency:** 12.15 ms
- **Simulated Royalties Identified:** £31,850.45 (simulated for evaluation)

## Run Locally
```bash
pip install -r requirements.txt
python -m streamlit run src/app.py
```

FastAPI service:
```bash
uvicorn src.api:app --reload
```
