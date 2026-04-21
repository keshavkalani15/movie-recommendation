from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from poster_cache import POSTER_DIR, download_poster


ROOT_DIR = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT_DIR / "data" / "processed" / "movies_catalog.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and cache movie posters locally.")
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum number of posters to cache. 0 = all.")
    parser.add_argument("--sleep", type=float, default=0.0, help="Delay in seconds between downloads.")
    args = parser.parse_args()

    if not CATALOG_PATH.exists():
        raise FileNotFoundError(f"Catalog not found at {CATALOG_PATH}")

    df = pd.read_csv(CATALOG_PATH).fillna("")
    candidates = df[df["poster_url"].astype(str).str.startswith("http")].copy()

    if args.limit and args.limit > 0:
        candidates = candidates.head(args.limit)

    POSTER_DIR.mkdir(parents=True, exist_ok=True)
    cached = 0
    skipped = 0
    failed = 0

    for _, row in candidates.iterrows():
        movie_uid = str(row.get("movie_uid", "")).strip()
        poster_url = str(row.get("poster_url", "")).strip()
        if not movie_uid or not poster_url:
            skipped += 1
            continue

        local = download_poster(movie_uid, poster_url)
        if local:
            cached += 1
        else:
            failed += 1

        if args.sleep > 0:
            time.sleep(args.sleep)

    print(f"cached={cached} skipped={skipped} failed={failed} dir={POSTER_DIR}")


if __name__ == "__main__":
    main()
