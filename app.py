from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, render_template, request

from movie_recommender import MovieRecommender
from scripts.build_catalog import CATALOG_PATH, build_catalog


BASE_DIR = Path(__file__).resolve().parent


def create_app() -> Flask:
    app = Flask(__name__)

    if not CATALOG_PATH.exists():
        build_catalog()

    recommender = MovieRecommender(CATALOG_PATH)

    def clamp_limit(value: object, default: int = 10, maximum: int = 20) -> int:
        try:
            limit = int(value)
        except (TypeError, ValueError):
            limit = default
        return max(1, min(limit, maximum))

    @app.get("/")
    def index():
        return render_template(
            "index.html",
            stats=recommender.stats(),
            featured_movies=recommender.featured_movies(8),
        )

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "movies": recommender.movie_count})

    @app.get("/api/stats")
    def stats():
        return jsonify(recommender.stats())

    @app.get("/api/search")
    def search():
        query = request.args.get("q", "")
        limit = clamp_limit(request.args.get("limit", 10))
        return jsonify({"query": query, "results": recommender.search(query, limit=limit)})

    @app.get("/api/random")
    def random_movie():
        seed = recommender.random_movie()
        payload = recommender.recommend(movie_uid=seed["movie_uid"], limit=6)
        return jsonify(payload)

    @app.post("/api/recommend")
    def recommend():
        payload = request.get_json(silent=True) or request.form or {}
        movie_uid = payload.get("movie_uid") or payload.get("uid")
        title = payload.get("title") or payload.get("query")
        limit = clamp_limit(payload.get("limit", 10))
        try:
            result = recommender.recommend(movie_uid=movie_uid, title=title, limit=limit)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)

