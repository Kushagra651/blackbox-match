"""Canonical catalog ingestion (MusicBrainz) and synthetic noisy cue-sheet generator."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRO_SOCIETIES = [
    "PRS for Music (UK)",
    "ASCAP (US)",
    "BMI (US)",
    "GEMA (DE)",
    "SACEM (FR)",
    "JASRAC (JP)",
    "SOCAN (CA)",
    "APRA AMCOS (AU)",
]

FALLBACK_TRACKS = [
    ("Blinding Lights", "The Weeknd", ["The Wkend", "Abel Tesfaye"], "USUG11904206"),
    ("Shape of You", "Ed Sheeran", ["Edward Sheeran"], "GBAHS1600463"),
    ("Levitating", "Dua Lipa", ["Dua Lipa feat. DaBaby"], "GBAHT2000311"),
    ("As It Was", "Harry Styles", ["H. Styles"], "USSM12200612"),
    ("Bad Guy", "Billie Eilish", ["B. Eilish"], "USUM71900764"),
    ("Someone You Loved", "Lewis Capaldi", ["L. Capaldi"], "DEUM71807062"),
    ("Dance Monkey", "Tones and I", ["Tones & I"], "QZES91982315"),
    ("Watermelon Sugar", "Harry Styles", ["H. Styles"], "USSM11904347"),
    ("Circles", "Post Malone", ["Austin Post"], "USUM71915699"),
    ("Sunflower", "Post Malone & Swae Lee", ["Post Malone", "Swae Lee"], "USUM71814888"),
    ("Starboy", "The Weeknd feat. Daft Punk", ["The Weeknd", "Daft Punk"], "USUG11600976"),
    ("Stay", "The Kid LAROI & Justin Bieber", ["Kid LAROI", "J. Bieber"], "USSM12103949"),
    ("Heat Waves", "Glass Animals", ["Glass Animals UK"], "GBUM72000433"),
    ("Peaches", "Justin Bieber", ["J. Bieber"], "USUM72102636"),
    ("Save Your Tears", "The Weeknd", ["The Wkend"], "USUG12000658"),
    ("Drivers License", "Olivia Rodrigo", ["O. Rodrigo"], "USUM72024542"),
    ("Good 4 U", "Olivia Rodrigo", ["O. Rodrigo"], "USUM72105579"),
    ("Montero (Call Me By Your Name)", "Lil Nas X", ["Montero Hill"], "USSM12100856"),
    ("Industry Baby", "Lil Nas X & Jack Harlow", ["Lil Nas X", "Jack Harlow"], "USSM12104123"),
    ("Cold Heart", "Elton John & Dua Lipa", ["Elton John", "Dua Lipa"], "GBUM72104705"),
]


def fetch_musicbrainz_catalog(target_count: int = 500) -> list[dict[str, Any]]:
    """Fetch real recordings from MusicBrainz API, falling back to expanded seed data if offline."""
    headers = {"User-Agent": "BlackBoxMatch/0.1 (contact@monetunes-demo.local)"}
    queries = ["tag:pop", "tag:rock", "tag:electronic", "tag:hip-hop", "tag:indie"]
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for q in queries:
        if len(records) >= target_count:
            break
        try:
            resp = requests.get(
                "https://musicbrainz.org/ws/2/recording/",
                params={"query": q, "fmt": "json", "limit": 100, "inc": "isrcs+aliases"},
                headers=headers,
                timeout=10,
            )
            if resp.status_code != 200:
                continue
            for item in resp.json().get("recordings", []):
                mbid = item.get("id")
                title = (item.get("title") or "").strip()
                credits = item.get("artist-credit") or []
                artist = credits[0].get("name", "").strip() if credits else ""
                if not mbid or not title or not artist or mbid in seen_ids:
                    continue
                aliases = [
                    a.get("name", "").strip()
                    for a in (credits[0].get("artist", {}).get("aliases") or [])
                    if a.get("name")
                ]
                isrcs = item.get("isrcs") or []
                records.append(
                    {
                        "recording_id": mbid,
                        "title": title,
                        "artist": artist,
                        "aliases": list(dict.fromkeys(aliases))[:5],
                        "isrc": isrcs[0] if isrcs else "",
                        "source": "musicbrainz",
                    }
                )
                seen_ids.add(mbid)
                if len(records) >= target_count:
                    break
            time.sleep(1.05)
        except requests.RequestException:
            break

    if len(records) < 100:
        for idx, (title, artist, aliases, isrc) in enumerate(FALLBACK_TRACKS):
            records.append(
                {
                    "recording_id": f"seed-{idx:04d}",
                    "title": title,
                    "artist": artist,
                    "aliases": aliases,
                    "isrc": isrc,
                    "source": "seed_fallback",
                }
            )
    return records[:target_count]


def _typo(text: str, rng: random.Random) -> str:
    if len(text) < 4:
        return text
    chars = list(text)
    i = rng.randint(1, len(chars) - 2)
    op = rng.choice(["drop", "swap", "replace"])
    if op == "drop":
        chars.pop(i)
    elif op == "swap":
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
    else:
        chars[i] = rng.choice("aeioubcdfgklmnprst")
    return "".join(chars)


def generate_noisy_cue_sheets(
    catalog: list[dict[str, Any]],
    total_records: int = 300,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate synthetic noisy PRO/CMO cue sheets with ground-truth mapping, split into val and test."""
    rng = random.Random(seed)
    cue_sheets: list[dict[str, Any]] = []

    for i in range(total_records):
        noise_type = rng.choices(
            ["clean", "typo", "missing_isrc", "conflicting_isrc", "feat_swap", "version_tag", "non_catalog"],
            weights=[0.15, 0.25, 0.20, 0.10, 0.10, 0.10, 0.10],
        )[0]
        royalty = round(rng.uniform(12.0, 480.0), 2)
        society = rng.choice(PRO_SOCIETIES)

        if noise_type == "non_catalog":
            cue_sheets.append(
                {
                    "cue_id": f"CUE-{i:04d}",
                    "raw_title": f"Unregistered Demo Track {i}",
                    "raw_artist": f"Unknown Indie Artist {i}",
                    "raw_isrc": "",
                    "pro_society": society,
                    "simulated_royalty_gbp": royalty,
                    "noise_type": noise_type,
                    "ground_truth_id": None,
                }
            )
            continue

        rec = rng.choice(catalog)
        raw_title = rec["title"]
        raw_artist = rec["artist"]
        raw_isrc = rec["isrc"]

        if noise_type == "typo":
            raw_title = _typo(raw_title, rng)
            raw_artist = _typo(raw_artist, rng)
            raw_isrc = ""
        elif noise_type == "missing_isrc":
            raw_isrc = ""
        elif noise_type == "conflicting_isrc":
            raw_isrc = f"XXZZ{rng.randint(10000000, 99999999)}"
        elif noise_type == "feat_swap":
            if rec["aliases"]:
                raw_artist = rng.choice(rec["aliases"])
            else:
                raw_artist = f"{raw_artist} feat. Guest"
            raw_isrc = ""
        elif noise_type == "version_tag":
            raw_title = f"{raw_title} {rng.choice(['(Radio Edit)', '(Live)', '(Acoustic)', '(Remix)'])}"
            raw_isrc = ""

        cue_sheets.append(
            {
                "cue_id": f"CUE-{i:04d}",
                "raw_title": raw_title,
                "raw_artist": raw_artist,
                "raw_isrc": raw_isrc,
                "pro_society": society,
                "simulated_royalty_gbp": royalty,
                "noise_type": noise_type,
                "ground_truth_id": rec["recording_id"],
            }
        )

    rng.shuffle(cue_sheets)
    split_idx = int(len(cue_sheets) * 0.4)
    return cue_sheets[:split_idx], cue_sheets[split_idx:]


def build_datasets(target_catalog: int = 500, total_cues: int = 300) -> dict[str, int]:
    """Fetch catalog, generate val/test cue sheets, and save to data/."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    catalog = fetch_musicbrainz_catalog(target_count=target_catalog)
    val_cues, test_cues = generate_noisy_cue_sheets(catalog, total_records=total_cues)

    (DATA_DIR / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    (DATA_DIR / "val_cues.json").write_text(json.dumps(val_cues, indent=2), encoding="utf-8")
    (DATA_DIR / "test_cues.json").write_text(json.dumps(test_cues, indent=2), encoding="utf-8")

    return {"catalog": len(catalog), "val": len(val_cues), "test": len(test_cues)}


if __name__ == "__main__":
    counts = build_datasets()
    print(f"Built datasets: {counts}")
