"""Fetch ~1000 diverse movies from TMDB with metadata, crew, keywords, and franchise info."""

import os
import time
import json
from pathlib import Path

import requests
import pandas as pd

from load_env import load_env
load_env()


TMDB_KEY = os.getenv("TMDB_API_KEY")
BASE = "https://api.themoviedb.org/3"

# pull movies across genres, decades, ratings, and revenue to get a diverse set
DISCOVER_CONFIGS = [
    {"sort_by": "popularity.desc", "primary_release_date.gte": "1970-01-01", "primary_release_date.lte": "1979-12-31", "pages": 4},
    {"sort_by": "popularity.desc", "primary_release_date.gte": "1980-01-01", "primary_release_date.lte": "1989-12-31", "pages": 6},
    {"sort_by": "popularity.desc", "primary_release_date.gte": "1990-01-01", "primary_release_date.lte": "1999-12-31", "pages": 6},
    {"sort_by": "popularity.desc", "primary_release_date.gte": "2000-01-01", "primary_release_date.lte": "2009-12-31", "pages": 6},
    {"sort_by": "popularity.desc", "primary_release_date.gte": "2010-01-01", "primary_release_date.lte": "2019-12-31", "pages": 6},
    {"sort_by": "popularity.desc", "primary_release_date.gte": "2020-01-01", "primary_release_date.lte": "2025-12-31", "pages": 5},
    {"sort_by": "vote_average.desc", "vote_count.gte": "500", "pages": 5},
    {"sort_by": "vote_average.asc", "vote_count.gte": "500", "pages": 4},
    {"sort_by": "revenue.desc", "pages": 5},
    {"sort_by": "popularity.desc", "with_genres": "28", "pages": 3},
    {"sort_by": "popularity.desc", "with_genres": "35", "pages": 3},
    {"sort_by": "popularity.desc", "with_genres": "27", "pages": 3},
    {"sort_by": "popularity.desc", "with_genres": "18", "pages": 3},
    {"sort_by": "popularity.desc", "with_genres": "16", "pages": 3},
    {"sort_by": "popularity.desc", "with_genres": "99", "pages": 2},
    {"sort_by": "popularity.desc", "with_genres": "10749", "pages": 2},
]

ADAPTATION_KEYWORDS = [
    "based on novel or book", "based on comic", "based on true story",
    "based on short story", "based on play or musical", "remake",
    "based on video game", "based on tv series",
]


def discover_movies(config):
    """Run a discover query, return list of movie IDs."""
    movie_ids = []
    pages = config.pop("pages", 1)

    for page in range(1, pages + 1):
        params = {"api_key": TMDB_KEY, "language": "en-US", "page": page,
                  "include_adult": "false", **config}
        resp = requests.get(f"{BASE}/discover/movie", params=params, timeout=15)
        resp.raise_for_status()
        movie_ids.extend([m["id"] for m in resp.json().get("results", [])])
        time.sleep(0.25)

    return movie_ids


def fetch_movie_details(movie_id):
    """Fetch full details for one movie including credits and keywords."""
    params = {"api_key": TMDB_KEY, "language": "en-US",
              "append_to_response": "credits,keywords"}

    try:
        resp = requests.get(f"{BASE}/movie/{movie_id}", params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"  [ERROR] Movie {movie_id}: {e}")
        return None

    crew = data.get("credits", {}).get("crew", [])
    cast = data.get("credits", {}).get("cast", [])
    keywords = [k["name"] for k in data.get("keywords", {}).get("keywords", [])]
    genres = [g["name"] for g in data.get("genres", [])]
    companies = [c["name"] for c in data.get("production_companies", [])]
    collection = data.get("belongs_to_collection")

    # check if it's an adaptation based on keywords
    adaptation_type = None
    for kw in keywords:
        for ak in ADAPTATION_KEYWORDS:
            if ak in kw.lower():
                adaptation_type = kw
                break
        if adaptation_type:
            break

    return {
        "tmdb_id": data.get("id"),
        "imdb_id": data.get("imdb_id"),
        "title": data.get("title"),
        "release_date": data.get("release_date"),
        "year": int(data["release_date"][:4]) if data.get("release_date") else None,
        "genres": "|".join(genres),
        "budget": data.get("budget", 0),
        "revenue": data.get("revenue", 0),
        "runtime": data.get("runtime"),
        "vote_average": data.get("vote_average"),
        "vote_count": data.get("vote_count"),
        "popularity": data.get("popularity"),
        "original_language": data.get("original_language"),
        "directors": "|".join(c["name"] for c in crew if c.get("job") == "Director"),
        "cinematographers": "|".join(c["name"] for c in crew if c.get("job") == "Director of Photography"),
        "composers": "|".join(c["name"] for c in crew if c.get("job") == "Original Music Composer"),
        "editors": "|".join(c["name"] for c in crew if c.get("job") == "Editor"),
        "top_cast": "|".join(c["name"] for c in cast[:5]),
        "production_companies": "|".join(companies),
        "keywords": "|".join(keywords),
        "is_franchise": collection is not None,
        "franchise_name": collection["name"] if collection else "",
        "adaptation_type": adaptation_type or "",
        "overview": data.get("overview", ""),
    }


def main():
    if not TMDB_KEY:
        raise RuntimeError("TMDB_API_KEY not set")

    # discover movie IDs across all configs
    all_ids = set()
    for i, config in enumerate(DISCOVER_CONFIGS):
        config_copy = config.copy()
        ids = discover_movies(config_copy)
        print(f"[{i+1}/{len(DISCOVER_CONFIGS)}] got {len(ids)} movies")
        all_ids.update(ids)

    print(f"\nUnique IDs: {len(all_ids)}")

    # fetch full details
    movies = []
    for i, mid in enumerate(sorted(all_ids), 1):
        if i % 25 == 0:
            print(f"  fetching {i}/{len(all_ids)}...")
        details = fetch_movie_details(mid)
        if details and details["imdb_id"]:
            movies.append(details)
        time.sleep(0.25)

    print(f"\nMovies with details: {len(movies)}")

    # save json
    json_path = Path("data/raw/tmdb_movies.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(movies, f, indent=2)

    # save csv
    df = pd.DataFrame(movies)
    csv_path = Path("data/processed/tmdb_movies.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"Saved {csv_path} — {df.shape}")


if __name__ == "__main__":
    main()
