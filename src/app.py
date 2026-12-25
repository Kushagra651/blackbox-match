"""Monetunes-styled BlackBox Match dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from src.matcher import HybridRoyaltyMatcher

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

st.set_page_config(page_title="Monetunes | BlackBox Match", page_icon="🎵", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0B0B0D;
        color: #FFFFFF;
    }
    section[data-testid="stSidebar"] {
        background-color: #121215;
        border-right: 1px solid #27272A;
    }
    div[data-testid="stMetric"] {
        background-color: #141418;
        border: 1px solid #27272A;
        padding: 16px 20px;
        border-radius: 10px;
    }
    div[data-testid="stMetricValue"] {
        color: #FFFFFF;
        font-weight: 700;
    }
    div[data-testid="stMetricLabel"] {
        color: #9CA3AF;
        font-size: 0.85rem;
    }
    .stButton > button[kind="primary"] {
        background-color: #E11D48;
        border: none;
        color: #FFFFFF;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.55rem 1.25rem;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #BE123C;
    }
    .hero-box {
        background: linear-gradient(135deg, #141418 0%, #0B0B0D 100%);
        border: 1px solid #27272A;
        border-radius: 12px;
        padding: 28px 32px;
        margin-bottom: 24px;
    }
    .hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        line-height: 1.15;
        margin: 0 0 10px 0;
        color: #FFFFFF;
    }
    .hero-accent {
        color: #E11D48;
    }
    .hero-sub {
        color: #9CA3AF;
        font-size: 1rem;
        margin: 0;
    }
    .pro-pill {
        display: inline-block;
        background: #1C1C22;
        border: 1px solid #2E2E38;
        color: #E5E7EB;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.78rem;
        margin-right: 6px;
        margin-top: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_matcher() -> HybridRoyaltyMatcher:
    catalog = json.loads((DATA_DIR / "catalog.json").read_text(encoding="utf-8"))
    return HybridRoyaltyMatcher(catalog)


def load_json(name: str):
    path = DATA_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


st.sidebar.markdown("## <span style='color:#E11D48'>monetunes</span>", unsafe_allow_html=True)
st.sidebar.caption("BlackBox Royalty Recovery Engine")
page = st.sidebar.radio(
    "Workspace",
    ["Royalty Recovery Overview", "Unclaimed Income Finder", "Evaluation & Safety", "How I Can Help"],
)
st.sidebar.markdown("---")
st.sidebar.caption("All £ royalty figures are **simulated** for evaluation.")

matcher = load_matcher()
test_cues = load_json("test_cues.json") or []
eval_report = load_json("eval_report.json") or {}

st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">Find royalties you're <span class="hero-accent">owed.</span></div>
        <p class="hero-sub">Hybrid BM25 + FAISS + RRF matching across 200+ global collection societies with ISRC conflict guardrails.</p>
        <div>
            <span class="pro-pill">PRS for Music (UK)</span>
            <span class="pro-pill">ASCAP (US)</span>
            <span class="pro-pill">GEMA (DE)</span>
            <span class="pro-pill">SACEM (FR)</span>
            <span class="pro-pill">JASRAC (JP)</span>
            <span class="pro-pill" style="border-color:#E11D48;color:#E11D48;">200+ Societies</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Royalty Recovery Overview":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cue Sheets Evaluated", eval_report.get("total_records", len(test_cues)))
    c2.metric("Auto-Match Precision", f"{eval_report.get('auto_match_precision', 0) * 100:.1f}%")
    c3.metric("False Auto-Matches", eval_report.get("false_auto_matches", 0))
    c4.metric(
        "Simulated £ Identified",
        f"£{eval_report.get('simulated_royalties_identified_gbp', 0):,.2f}",
    )

    st.subheader("Decision Breakdown")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Auto-Match", f"{eval_report.get('auto_match_pct', 0):.1f}%")
    b2.metric("Human Review", f"{eval_report.get('human_review_pct', 0):.1f}%")
    b3.metric("Unmatched", f"{eval_report.get('unmatched_pct', 0):.1f}%")
    b4.metric("Avg Latency", f"{eval_report.get('avg_latency_ms', 0):.1f} ms")

    st.subheader("PRO / CMO Cue-Sheet Queue")
    rows = []
    for cue in test_cues[:25]:
        res = matcher.match(cue["raw_title"], cue["raw_artist"], cue.get("raw_isrc", ""), top_k=1)
        best = res["best_match"] or {}
        rows.append(
            {
                "Cue ID": cue["cue_id"],
                "PRO / CMO": cue["pro_society"],
                "Raw Title": cue["raw_title"],
                "Raw Artist": cue["raw_artist"],
                "Matched Title": best.get("title", "-"),
                "Matched Artist": best.get("artist", "-"),
                "Confidence": best.get("confidence", 0.0),
                "Decision": res["decision"],
                "Simulated £": cue["simulated_royalty_gbp"],
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

elif page == "Unclaimed Income Finder":
    st.subheader("Unclaimed Income Finder (Live Matcher)")
    col1, col2, col3 = st.columns(3)
    raw_title = col1.text_input("Cue-Sheet Song Title", "Blinding Lites")
    raw_artist = col2.text_input("Cue-Sheet Artist", "The Wkend")
    raw_isrc = col3.text_input("ISRC (leave blank if missing)", "")

    if st.button("Find my royalties", type="primary"):
        res = matcher.match(raw_title, raw_artist, raw_isrc, top_k=5)
        st.markdown(f"### Decision: `{res['decision']}`")
        st.write(f"**Reason:** {res['reason']} (Latency: {res['latency_ms']} ms)")
        if res["candidates"]:
            st.dataframe(pd.DataFrame(res["candidates"]), use_container_width=True)

elif page == "Evaluation & Safety":
    st.subheader("Held-Out Evaluation & Payout Safety")
    st.json(eval_report)

elif page == "How I Can Help":
    st.subheader("3 Things I Would Build Next for Monetunes")
    st.write(
        "This prototype shows how I approach metadata matching. Here are three practical "
        "improvements I would ship next to help Monetunes recover more black-box royalties "
        "without risking wrong payouts."
    )

    st.markdown("#### 1. Cross-encoder reranking for the review queue")
    st.write(
        "Right now, about 13% of cue sheets land in Human Review because fast retrieval "
        "cannot tell subtle title/artist swaps apart. Adding a small cross-encoder on just "
        "those top-5 candidates would clear most of the review queue automatically while "
        "keeping false auto-matches near zero."
    )

    st.markdown("#### 2. Hard identifier & split-sheet validation")
    st.write(
        "Text similarity should never override a conflicting ISRC, ISWC, or IPI number. "
        "I would wire in strict identifier checks and writer-split validation before any "
        "match is approved for payout, so we never send money to the wrong rights holder."
    )

    st.markdown("#### 3. Feedback loop from rights-admin approvals")
    st.write(
        "Every time a human reviewer approves or rejects a match, that decision is free "
        "training data. Logging those decisions lets us calibrate confidence thresholds per "
        "PRO/CMO (for example, GEMA vs. JASRAC) and improve recall over time."
    )

    st.markdown("---")
    st.write(
        "**How I can help:** I work across Python, FastAPI, retrieval pipelines, and ML "
        "monitoring. I can own this matching service end-to-end, from data ingestion and "
        "evaluation to shipping the API."
    )
