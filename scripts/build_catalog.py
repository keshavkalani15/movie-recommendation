from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
CATALOG_PATH = PROCESSED_DIR / "movies_catalog.csv"
STATS_PATH = PROCESSED_DIR / "catalog_stats.json"
VECTORIZER_PATH = PROCESSED_DIR / "vectorizer.joblib"
MATRIX_PATH = PROCESSED_DIR / "tfidf_matrix.joblib"
KNN_MODEL_PATH = PROCESSED_DIR / "knn_model.joblib"

LIST_SPLIT_RE = re.compile(r"\s*(?:\||,|/|;)\s*")
NORMALIZE_SEARCH_RE = re.compile(r"[^a-z0-9]+")
WHITESPACE_RE = re.compile(r"\s+")


def clean_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and np.isnan(value):
        return ""

    text = str(value).strip()
    if not text or text in {"\\N", "nan", "None"}:
        return ""

    text = text.replace("\r", " ").replace("\n", " ")
    return WHITESPACE_RE.sub(" ", text).strip()


def split_values(value: object) -> list[str]:
    text = clean_text(value)
    if not text:
        return []
    parts = [clean_text(part) for part in LIST_SPLIT_RE.split(text)]
    return [part for part in parts if part and part != "\\N"]


def unique_join(values: Iterable[object], separator: str = " | ") -> str:
    seen: list[str] = []
    for value in values:
        text = clean_text(value)
        if text and text not in seen:
            seen.append(text)
    return separator.join(seen)


def first_nonempty(values: Iterable[object]) -> str:
    for value in values:
        text = clean_text(value)
        if text:
            return text
    return ""


def normalize_search_text(value: object) -> str:
    text = clean_text(value).lower()
    text = NORMALIZE_SEARCH_RE.sub(" ", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def normalize_key(title: object, year: object) -> str:
    title_key = normalize_search_text(title).replace(" ", "")
    year_text = clean_text(year)
    if year_text and year_text != "nan":
        return f"{title_key}|{year_text}"
    return title_key


def combine_text(*parts: object, limit: int = 2200) -> str:
    values = [clean_text(part) for part in parts]
    text = " ".join(part for part in values if part)
    return WHITESPACE_RE.sub(" ", text).strip()[:limit]


def load_people_map(path: Path) -> dict[str, str]:
    frame = pd.read_csv(path, dtype=str).fillna("")
    mapping: dict[str, str] = {}
    for row in frame.itertuples(index=False):
        crew_id = clean_text(getattr(row, "crew_id", ""))
        name = clean_text(getattr(row, "name", ""))
        if crew_id and name:
            mapping[crew_id] = name
    return mapping


def resolve_names(raw_ids: object, people_map: dict[str, str]) -> str:
    names: list[str] = []
    for token in split_values(raw_ids):
        resolved = people_map.get(token, "")
        if resolved and resolved not in names:
            names.append(resolved)
    return " | ".join(names)


def prepare_timdb() -> pd.DataFrame:
    full_path = RAW_DIR / "timdb_bollywood_full.csv"
    crew_path = RAW_DIR / "timdb_bollywood_crew.csv"
    crew_people_path = RAW_DIR / "timdb_bollywood_crew_data.csv"
    writer_people_path = RAW_DIR / "timdb_bollywood_writers_data.csv"

    full = pd.read_csv(full_path, dtype=str).fillna("")
    crew = pd.read_csv(crew_path, dtype=str).fillna("")
    crew_people = load_people_map(crew_people_path)
    writer_people = load_people_map(writer_people_path)

    people_map = {**crew_people, **writer_people}

    crew["director_names"] = crew["directors"].apply(lambda value: resolve_names(value, people_map))
    crew["writer_names"] = crew["writers"].apply(lambda value: resolve_names(value, people_map))

    merged = full.merge(
        crew[["imdb_id", "director_names", "writer_names"]],
        on="imdb_id",
        how="left",
    )

    merged["title"] = merged.apply(
        lambda row: first_nonempty([row.get("title_y"), row.get("original_title"), row.get("title_x")]),
        axis=1,
    )
    merged["year"] = pd.to_numeric(merged["year_of_release"], errors="coerce")
    merged["genres"] = merged["genres"].map(clean_text)
    merged["director"] = merged["director_names"].map(clean_text)
    merged["writers"] = merged["writer_names"].map(clean_text)
    merged["cast"] = merged["actors"].map(clean_text)
    merged["overview"] = merged.apply(lambda row: combine_text(row.get("summary"), row.get("story"), row.get("tagline")), axis=1)
    merged["rating"] = pd.to_numeric(merged["imdb_rating"], errors="coerce")
    merged["votes"] = pd.to_numeric(merged["imdb_votes"], errors="coerce")
    merged["runtime"] = pd.to_numeric(merged["runtime"], errors="coerce")
    merged["release_date"] = merged["release_date"].map(clean_text)
    merged["source"] = "timdb"
    merged["language"] = "Hindi"
    merged["source_movie_id"] = merged["imdb_id"].map(clean_text)

    columns = [
        "title",
        "year",
        "genres",
        "overview",
        "director",
        "writers",
        "cast",
        "rating",
        "votes",
        "runtime",
        "poster_path",
        "release_date",
        "source",
        "language",
        "source_movie_id",
    ]
    result = merged[columns].copy()
    result["merge_key"] = result.apply(lambda row: normalize_key(row["title"], row["year"]), axis=1)
    result = result[result["title"].str.len() > 0]
    result = result[result["year"].notna()]
    return result


def prepare_devensingh() -> pd.DataFrame:
    source_path = RAW_DIR / "devensingh_bollywood.csv"
    dev = pd.read_csv(source_path, dtype=str).fillna("")
    if "Unnamed: 0" in dev.columns:
        dev = dev.drop(columns=["Unnamed: 0"])

    dev["title"] = dev["movie_name"].map(clean_text)
    dev["year"] = pd.to_numeric(dev["year"], errors="coerce")
    dev["genres"] = dev.get("genre", "").map(clean_text)
    dev["overview"] = dev.get("overview", "").map(clean_text)
    dev["director"] = dev.get("director", "").map(clean_text)
    dev["writers"] = ""
    dev["cast"] = dev.get("cast", "").map(clean_text)
    dev["rating"] = pd.to_numeric(dev.get("rating", np.nan), errors="coerce")
    dev["votes"] = np.nan
    dev["runtime"] = np.nan
    dev["release_date"] = ""
    dev["source"] = "devensingh"
    dev["language"] = "Hindi"
    dev["source_movie_id"] = dev.get("movie_id", "").map(clean_text)

    columns = [
        "title",
        "year",
        "genres",
        "overview",
        "director",
        "writers",
        "cast",
        "rating",
        "votes",
        "runtime",
        "release_date",
        "source",
        "language",
        "source_movie_id",
    ]
    result = dev[columns].copy()
    result = result[result["title"].str.len() > 0]
    result = result[result["year"].notna()]
    result["merge_key"] = result.apply(lambda row: normalize_key(row["title"], row["year"]), axis=1)
    return result


def aggregate_group(group: pd.DataFrame) -> pd.Series:
    title = first_nonempty(group["title"])
    year_values = pd.to_numeric(group["year"], errors="coerce").dropna()
    year = int(year_values.iloc[0]) if not year_values.empty else np.nan

    genres = unique_join(
        value
        for item in group["genres"].tolist()
        for value in split_values(item)
    )
    director = unique_join(
        value
        for item in group["director"].tolist()
        for value in split_values(item)
    )
    writers = unique_join(
        value
        for item in group["writers"].tolist()
        for value in split_values(item)
    )
    cast = unique_join(
        value
        for item in group["cast"].tolist()
        for value in split_values(item)
    )
    overview_candidates = []
    for item in group["overview"].tolist():
        text = clean_text(item)
        if text and text not in overview_candidates:
            overview_candidates.append(text)
    overview_candidates.sort(key=len, reverse=True)
    overview = " ".join(overview_candidates[:2]).strip()
    overview = WHITESPACE_RE.sub(" ", overview)[:2200]

    ratings = pd.to_numeric(group["rating"], errors="coerce").dropna()
    votes = pd.to_numeric(group["votes"], errors="coerce").dropna()
    runtimes = pd.to_numeric(group["runtime"], errors="coerce").dropna()

    release_date = first_nonempty(group["release_date"])
    language = first_nonempty(group["language"]) or "Hindi"

    source_values = []
    source_movie_ids = []
    for item in group["source"].tolist():
        text = clean_text(item)
        if text and text not in source_values:
            source_values.append(text)
    for item in group["source_movie_id"].tolist():
        text = clean_text(item)
        if text and text not in source_movie_ids:
            source_movie_ids.append(text)

    content = combine_text(
        title,
        title,
        genres,
        genres,
        director,
        director,
        cast,
        cast,
        writers,
        overview,
        limit=5000,
    )

    return pd.Series(
        {
            "title": title,
            "year": year,
            "genres": genres,
            "overview": overview,
            "director": director,
            "writers": writers,
            "cast": cast,
            "rating": round(float(ratings.mean()), 2) if not ratings.empty else np.nan,
            "votes": int(votes.max()) if not votes.empty else np.nan,
            "runtime": int(runtimes.median()) if not runtimes.empty else np.nan,
            "release_date": release_date,
            "source": " | ".join(source_values),
            "language": language,
            "source_movie_id": " | ".join(source_movie_ids),
            "content": content,
        }
    )


def build_catalog() -> pd.DataFrame:
    if not RAW_DIR.exists():
        raise FileNotFoundError(f"Missing raw data directory: {RAW_DIR}")

    timdb = prepare_timdb()
    devensingh = prepare_devensingh()

    combined = pd.concat([timdb, devensingh], ignore_index=True)
    combined = combined[combined["merge_key"].str.len() > 0]
    aggregate_columns = [
        "title",
        "year",
        "genres",
        "overview",
        "director",
        "writers",
        "cast",
        "rating",
        "votes",
        "runtime",
        "release_date",
        "source",
        "language",
        "source_movie_id",
    ]
    merged = (
        combined.groupby("merge_key", sort=False, dropna=False)[aggregate_columns]
        .apply(aggregate_group)
        .reset_index()
    )

    merged["movie_uid"] = [f"m{i:05d}" for i in range(1, len(merged) + 1)]
    merged["title_search"] = merged["title"].map(normalize_search_text)
    merged["title_norm"] = merged["title_search"].str.replace(" ", "", regex=False)
    merged["genre_tokens"] = merged["genres"].map(lambda value: " | ".join(split_values(value)))
    merged["director_tokens"] = merged["director"].map(lambda value: " | ".join(split_values(value)))
    merged["cast_tokens"] = merged["cast"].map(lambda value: " | ".join(split_values(value)))
    merged["decade"] = merged["year"].apply(lambda value: int(value // 10 * 10) if pd.notna(value) else np.nan)
    merged["year"] = pd.to_numeric(merged["year"], errors="coerce").astype("Int64")
    merged["content"] = merged["content"].map(clean_text)

    merged = merged[
        [
            "movie_uid",
            "merge_key",
            "title",
            "year",
            "genres",
            "overview",
            "director",
            "writers",
            "cast",
            "rating",
            "votes",
            "runtime",
            "release_date",
            "source",
            "language",
            "source_movie_id",
            "content",
            "title_search",
            "title_norm",
            "genre_tokens",
            "director_tokens",
            "cast_tokens",
            "decade",
        ]
    ].copy()

    merged = merged.sort_values(
        by=["year", "rating", "votes", "title"],
        ascending=[False, False, False, True],
        na_position="last",
    ).reset_index(drop=True)
    merged["movie_uid"] = [f"m{i:05d}" for i in range(1, len(merged) + 1)]

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    merged.to_csv(CATALOG_PATH, index=False)

    stats = {
        "total_movies": int(len(merged)),
        "year_min": int(merged["year"].min()),
        "year_max": int(merged["year"].max()),
        "avg_rating": round(float(pd.to_numeric(merged["rating"], errors="coerce").dropna().mean()), 2),
        "unique_genres": int(
            len(
                {
                    genre
                    for value in merged["genres"].tolist()
                    for genre in split_values(value)
                }
            )
        ),
        "source_breakdown": merged["source"].value_counts().to_dict(),
    }
    STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print("Building similarity models...")
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        max_features=75000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(merged["content"])
    knn = NearestNeighbors(metric="cosine", algorithm="brute")
    knn.fit(matrix)

    print("Saving models to disk...")
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(matrix, MATRIX_PATH)
    joblib.dump(knn, KNN_MODEL_PATH)

    return merged


if __name__ == "__main__":
    catalog = build_catalog()
    print(f"Built catalog with {len(catalog)} movies at {CATALOG_PATH}")
