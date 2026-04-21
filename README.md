# ReelMatch

Hindi movie recommendation system built with Flask, scikit-learn, HTML, CSS, and JavaScript.

## What it does

- Merges two public Bollywood/Indian movie datasets into one Hindi catalog with 5,000+ unique titles.
- Builds a content-based recommender with TF-IDF and cosine nearest neighbors.
- Adds a lightweight re-ranking step using genre, cast, director, and year overlap.
- Serves a polished browser UI through Flask.

## Data sources

- TIMDB Indian movie database: `1950-2019/bollywood_full.csv`, `bollywood_crew.csv`, `bollywood_crew_data.csv`, and `bollywood_writers_data.csv`
- Deven Bhagtani Bollywood movie dataset: `IMDB-Movie-Dataset(2023-1951).csv`

After deduplication, the merged catalog contains 5,183 unique Hindi/Bollywood movies.

## Project layout

- `app.py` - Flask API and page routes
- `movie_recommender.py` - scikit-learn recommender logic
- `scripts/build_catalog.py` - merges and normalizes the raw CSV files
- `templates/index.html` - frontend template
- `static/style.css` - visual styling
- `static/app.js` - browser interaction logic

## Run it locally

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Build the merged catalog:

```bash
python scripts/build_catalog.py
```

3. Start the Flask app:

```bash
python app.py
```

4. Open the local server shown in the terminal.

## API endpoints

- `GET /api/stats`
- `GET /api/search?q=movie-title`
- `GET /api/random`
- `POST /api/recommend`

## Notes

- Poster images use TMDb-style poster URLs when available.
- The system is content-based, so it works best when the seed movie has a good overview, cast, or genre metadata.
