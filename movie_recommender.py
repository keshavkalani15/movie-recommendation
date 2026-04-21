from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from scripts.build_catalog import (
    CATALOG_PATH,
    KNN_MODEL_PATH,
    MATRIX_PATH,
    VECTORIZER_PATH,
)


WHITESPACE_RE = re.compile(r"\s+")
NORMALIZE_SEARCH_RE = re.compile(r"[^a-z0-9]+")
LIST_SPLIT_RE = re.compile(r"\s*(?:\||,|/|;)\s*")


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


def normalize_search_text(value: object) -> str:
    text = clean_text(value).lower()
    text = NORMALIZE_SEARCH_RE.sub(" ", text)
    return WHITESPACE_RE.sub(" ", text).strip()


def normalize_key(value: object) -> str:
    return normalize_search_text(value).replace(" ", "")


def first_nonempty(values: list[object]) -> str:
    for value in values:
        text = clean_text(value)
        if text:
            return text
    return ""


def jaccard(left: list[str], right: list[str]) -> float:
    left_set = {clean_text(item).lower() for item in left if clean_text(item)}
    right_set = {clean_text(item).lower() for item in right if clean_text(item)}
    if not left_set or not right_set:
        return 0.0
    return len(left_set & right_set) / len(left_set | right_set)


class MovieRecommender:
    def __init__(self, catalog_path: str | Path):
        self.catalog_path = Path(catalog_path)
        if not self.catalog_path.exists():
            raise FileNotFoundError(
                f"Processed catalog not found at {self.catalog_path}."
            )

        print(f"Loading catalog ({self.catalog_path.name})...")
        self.catalog = pd.read_csv(self.catalog_path).fillna("")
        
        # We don't need _prepare_catalog anymore because build_catalog.py does it all.
        # Just convert types.
        self.catalog["year"] = pd.to_numeric(self.catalog["year"], errors="coerce")
        self.catalog["rating"] = pd.to_numeric(self.catalog["rating"], errors="coerce")
        self.catalog["votes"] = pd.to_numeric(self.catalog["votes"], errors="coerce")
        
        # Pre-cache lists for faster reranking
        self.catalog["genre_list"] = self.catalog["genres"].map(split_values)
        self.catalog["director_list"] = self.catalog["director"].map(split_values)
        self.catalog["cast_list"] = self.catalog["cast"].map(split_values)

        print("Loading precomputed similarity models...")
        try:
            self.vectorizer = joblib.load(VECTORIZER_PATH)
            self.matrix = joblib.load(MATRIX_PATH)
            self.neighbors = joblib.load(KNN_MODEL_PATH)
        except Exception as e:
            print(f"Warning: Failed to load models: {e}. Fitting on the fly...")
            self._build_index()

        self.uid_to_index = {uid: idx for idx, uid in enumerate(self.catalog["movie_uid"].tolist())}
        self.title_index: dict[str, list[int]] = {}
        for idx, value in enumerate(self.catalog["title_search"].tolist()):
            key = normalize_search_text(value)
            self.title_index.setdefault(key, []).append(idx)

    def _prepare_catalog(self) -> None:
        # Legacy method, now build_catalog.py handles this
        pass

    def _build_content(self, row: pd.Series) -> str:
        # Kept for compatibility if someone calls _build_index()
        parts = [row.get("title", ""), row.get("genres", ""), row.get("director", ""), row.get("cast", ""), row.get("overview", "")]
        return " ".join(clean_text(part) for part in parts if clean_text(part))

    def _build_index(self) -> None:
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_features=75000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.matrix = self.vectorizer.fit_transform(self.catalog["content"])
        self.neighbors = NearestNeighbors(metric="cosine", algorithm="brute")
        self.neighbors.fit(self.matrix)

        self.uid_to_index = {uid: idx for idx, uid in enumerate(self.catalog["movie_uid"].tolist())}
        self.title_index: dict[str, list[int]] = {}
        for idx, value in enumerate(self.catalog["title_search"].tolist()):
            key = normalize_search_text(value)
            self.title_index.setdefault(key, []).append(idx)

    @property
    def movie_count(self) -> int:
        return int(len(self.catalog))

    def stats(self) -> dict[str, Any]:
        years = pd.to_numeric(self.catalog["year"], errors="coerce").dropna()
        ratings = pd.to_numeric(self.catalog["rating"], errors="coerce").dropna()
        genres = {
            genre
            for value in self.catalog["genres"].tolist()
            for genre in split_values(value)
        }
        return {
            "total_movies": self.movie_count,
            "year_min": int(years.min()) if not years.empty else None,
            "year_max": int(years.max()) if not years.empty else None,
            "avg_rating": round(float(ratings.mean()), 2) if not ratings.empty else None,
            "unique_genres": int(len(genres)),
            "model_type": "Hybrid TF-IDF + cosine neighbors",
            "language": "Hindi / Bollywood",
        }

    def _public_record(
        self,
        row: pd.Series,
        similarity: float | None = None,
        match_score: float | None = None,
        resolve_poster: bool = True,
    ) -> dict[str, Any]:
        year = row.get("year")
        rating = row.get("rating")
        votes = row.get("votes")
        runtime = row.get("runtime")
        record = {
            "movie_uid": row.get("movie_uid", ""),
            "title": row.get("title", ""),
            "year": int(year) if pd.notna(year) and str(year) not in {"", "nan"} else None,
            "genres": row.get("genres", ""),
            "director": row.get("director", ""),
            "writers": row.get("writers", ""),
            "cast": row.get("cast", ""),
            "overview": row.get("overview", ""),
            "rating": round(float(rating), 2) if pd.notna(rating) and str(rating) not in {"", "nan"} else None,
            "votes": int(votes) if pd.notna(votes) and str(votes) not in {"", "nan"} else None,
            "runtime": int(runtime) if pd.notna(runtime) and str(runtime) not in {"", "nan"} else None,
            "release_date": row.get("release_date", ""),
            "source": row.get("source", ""),
            "language": row.get("language", "Hindi"),
            "decade": int(row["decade"]) if pd.notna(row.get("decade")) and str(row.get("decade")) not in {"", "nan"} else None,
        }
        if similarity is not None:
            record["similarity"] = round(float(similarity), 4)
        if match_score is not None:
            record["match_score"] = round(float(match_score), 4)
        return record

    def get_movie(self, movie_uid: str) -> dict[str, Any] | None:
        idx = self.uid_to_index.get(clean_text(movie_uid))
        if idx is None:
            return None
        return self._public_record(self.catalog.iloc[idx])

    def random_movie(self, min_votes: int = 100) -> dict[str, Any]:
        candidates = self.catalog.copy()
        if "votes" in candidates.columns:
            votes = pd.to_numeric(candidates["votes"], errors="coerce").fillna(0)
            candidates = candidates.loc[votes >= min_votes]
        if candidates.empty:
            candidates = self.catalog
        candidates = self.catalog
        row = candidates.sample(1).iloc[0]
        return self._public_record(row)

    def featured_movies(self, limit: int = 8) -> list[dict[str, Any]]:
        frame = self.catalog.copy()
        frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce")
        frame["votes"] = pd.to_numeric(frame["votes"], errors="coerce")
        frame = frame.sort_values(
            by=["rating", "votes", "year", "title"],
            ascending=[False, False, False, True],
            na_position="last",
        )
        records = [self._public_record(row) for _, row in frame.head(limit).iterrows()]
        return records

    def search(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        text = normalize_search_text(query)
        if not text:
            return self.featured_movies(limit)

        # Vectorized search on title_search
        catalog = self.catalog
        exact_mask = catalog["title_search"] == text
        prefix_mask = catalog["title_search"].str.startswith(text, na=False)
        contains_mask = catalog["title_search"].str.contains(re.escape(text), na=False, regex=True)

        catalog = catalog.assign(match_score=0.0)
        catalog.loc[contains_mask, "match_score"] = 0.65
        catalog.loc[prefix_mask, "match_score"] = 0.9
        catalog.loc[exact_mask, "match_score"] = 1.0

        subset = catalog[catalog["match_score"] > 0].copy()

        if subset.empty:
            # TF-IDF fallback for search is often better than difflib
            query_vec = self.vectorizer.transform([text])
            distances, indices = self.neighbors.kneighbors(query_vec, n_neighbors=limit)
            results = []
            for idx, dist in zip(indices[0], distances[0]):
                score = 1.0 - dist
                if score > 0.1:
                    results.append(self._public_record(self.catalog.iloc[idx], match_score=score))
            return results

        subset = subset.sort_values(
            by=["match_score", "rating", "votes", "year", "title"],
            ascending=[False, False, False, False, True],
            na_position="last",
        )

        return [
            self._public_record(row, match_score=row["match_score"])
            for _, row in subset.head(limit).iterrows()
        ]

    def resolve_movie_uid(self, query: str) -> str | None:
        text = clean_text(query)
        if not text:
            return None

        if text in self.uid_to_index:
            return text

        matches = self.search(text, limit=5)
        if not matches:
            return None

        return matches[0]["movie_uid"]

    def _rerank(self, seed_idx: int, candidate_indices: list[int], distances: list[float]) -> list[tuple[float, int, float]]:
        seed = self.catalog.iloc[seed_idx]
        seed_genres = set(seed["genre_list"])
        seed_cast = set(seed["cast_list"])
        seed_director = set(seed["director_list"])
        seed_year = seed.get("year")

        ranked: list[tuple[float, int, float]] = []
        for candidate_idx, distance in zip(candidate_indices, distances):
            if candidate_idx == seed_idx:
                continue

            candidate = self.catalog.iloc[candidate_idx]
            base_similarity = max(0.0, 1.0 - float(distance))
            
            # Use set operations for faster overlap
            cand_genres = set(candidate["genre_list"])
            genre_overlap = len(seed_genres & cand_genres) / len(seed_genres | cand_genres) if seed_genres or cand_genres else 0
            
            cand_cast = set(candidate["cast_list"])
            cast_overlap = len(seed_cast & cand_cast) / len(seed_cast | cand_cast) if seed_cast or cand_cast else 0
            
            director_bonus = 1.0 if (seed_director & set(candidate["director_list"])) else 0.0

            candidate_year = candidate.get("year")
            year_bonus = 0.0
            if pd.notna(seed_year) and pd.notna(candidate_year):
                year_gap = abs(float(seed_year) - float(candidate_year))
                year_bonus = max(0.0, 1.0 - (year_gap / 25.0))

            # Adjusted weights for better accuracy
            final_score = (
                0.60 * base_similarity
                + 0.20 * genre_overlap
                + 0.10 * cast_overlap
                + 0.05 * director_bonus
                + 0.05 * year_bonus
            )
            
            ranked.append((final_score, candidate_idx, base_similarity))

        ranked.sort(key=lambda item: item[0], reverse=True)
        return ranked

    def recommend(self, movie_uid: str | None = None, title: str | None = None, limit: int = 10) -> dict[str, Any]:
        uid = clean_text(movie_uid) if movie_uid else self.resolve_movie_uid(title or "")
        if not uid:
            raise ValueError("Please provide a valid movie_uid or title.")

        seed_idx = self.uid_to_index.get(uid)
        if seed_idx is None:
            raise ValueError("The requested movie is not in the catalog.")

        candidate_count = min(len(self.catalog), max(100, limit * 10 + 1))
        distances, indices = self.neighbors.kneighbors(
            self.matrix[seed_idx],
            n_neighbors=candidate_count,
            return_distance=True,
        )

        ranked = self._rerank(seed_idx, indices[0].tolist(), distances[0].tolist())
        recommendations = [
            self._public_record(self.catalog.iloc[candidate_idx], similarity=base_similarity, match_score=final_score)
            for final_score, candidate_idx, base_similarity in ranked[:limit]
        ]
        return {
            "seed": self._public_record(self.catalog.iloc[seed_idx]),
            "recommendations": recommendations,
        }
