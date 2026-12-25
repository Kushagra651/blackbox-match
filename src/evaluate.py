"""Held-out evaluation and threshold calibration for BlackBox Match."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.matcher import HybridRoyaltyMatcher

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def evaluate_split(matcher: HybridRoyaltyMatcher, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute Precision@1, Recall@5, auto-match precision, false auto-matches, and latency."""
    total = len(records)
    in_catalog = [r for r in records if r["ground_truth_id"] is not None]

    p_at_1 = 0
    r_at_5 = 0
    auto_total = 0
    auto_correct = 0
    false_auto = 0
    review_count = 0
    unmatched_count = 0
    latencies: list[float] = []
    simulated_gbp_correct = 0.0
    simulated_gbp_misassigned = 0.0

    for rec in records:
        res = matcher.match(rec["raw_title"], rec["raw_artist"], rec.get("raw_isrc", ""), top_k=5)
        latencies.append(res["latency_ms"])
        gt = rec["ground_truth_id"]
        best = res["best_match"]
        cand_ids = [c["recording_id"] for c in res["candidates"]]
        decision = res["decision"]
        royalty = float(rec.get("simulated_royalty_gbp", 0.0))

        if gt is not None:
            if best and best["recording_id"] == gt:
                p_at_1 += 1
            if gt in cand_ids:
                r_at_5 += 1

        if decision == "Auto-match":
            auto_total += 1
            if best and gt is not None and best["recording_id"] == gt:
                auto_correct += 1
                simulated_gbp_correct += royalty
            else:
                false_auto += 1
                simulated_gbp_misassigned += royalty
        elif decision == "Human review":
            review_count += 1
        else:
            unmatched_count += 1

    return {
        "total_records": total,
        "precision_at_1": round(p_at_1 / len(in_catalog), 4) if in_catalog else 0.0,
        "recall_at_5": round(r_at_5 / len(in_catalog), 4) if in_catalog else 0.0,
        "auto_match_precision": round(auto_correct / auto_total, 4) if auto_total else 1.0,
        "false_auto_matches": false_auto,
        "auto_match_pct": round(auto_total / total * 100, 2) if total else 0.0,
        "human_review_pct": round(review_count / total * 100, 2) if total else 0.0,
        "unmatched_pct": round(unmatched_count / total * 100, 2) if total else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "simulated_royalties_identified_gbp": round(simulated_gbp_correct, 2),
        "simulated_royalties_misassigned_gbp": round(simulated_gbp_misassigned, 2),
    }


def run_evaluation() -> dict[str, Any]:
    catalog = json.loads((DATA_DIR / "catalog.json").read_text(encoding="utf-8"))
    test_cues = json.loads((DATA_DIR / "test_cues.json").read_text(encoding="utf-8"))
    matcher = HybridRoyaltyMatcher(catalog)
    metrics = evaluate_split(matcher, test_cues)
    (DATA_DIR / "eval_report.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    report = run_evaluation()
    print(json.dumps(report, indent=2))
