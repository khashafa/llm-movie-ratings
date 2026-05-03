"""Fetch IMDB, Rotten Tomatoes, and Metacritic ratings from OMDb for each movie."""

import os
import time
from pathlib import Path

import pandas as pd
import requests

from load_env import load_env
load_env()


OMDB_KEY = os.getenv("OMDB_API_KEY")
OMDB_URL = "http://www.omdbapi.com/"


def fetch_omdb(imdb_id):
    """Pull ratings and metadata from OMDb for a single IMDB ID."""
    try:
        resp = requests.get(OMDB_URL, params={"i": imdb_id, "apikey": OMDB_KEY}, timeout=10)
        data = resp.json()
    except Exception as e:
        print(f"  [ERROR] {imdb_id}: {e}")
        return None

    if data.get("Response") == "False":
        return None

    # parse ratings from the Ratings array
    rt_critic = None
    metacritic = None
    for r in data.get("Ratings", []):
        source = r.get("Source", "")
        value = r.get("Value", "")
        if source == "Rotten Tomatoes":
            try:
                rt_critic = int(value.replace("%", ""))
            except ValueError:
                pass
        elif source == "Metacritic":
            try:
                metacritic = int(value.split("/")[0])
            except (ValueError, IndexError):
                pass

    # imdb rating
    try:
        imdb_rating = float(data.get("imdbRating"))
    except (ValueError, TypeError):
        imdb_rating = None

    # votes
    try:
        imdb_votes = int(data.get("imdbVotes", "").replace(",", ""))
    except (ValueError, TypeError):
        imdb_votes = None

    # box office
    try:
        box_office = int(data.get("BoxOffice", "").replace("$", "").replace(",", ""))
    except (ValueError, TypeError):
        box_office = None

    return {
        "imdb_id": imdb_id,
        "omdb_imdb_rating": imdb_rating,
        "omdb_imdb_votes": imdb_votes,
        "rt_critic_score": rt_critic,
        "metacritic_score": metacritic,
        "mpaa_rating": data.get("Rated"),
        "awards": data.get("Awards"),
        "box_office_omdb": box_office,
    }


def main():
    if not OMDB_KEY:
        raise RuntimeError("OMDB_API_KEY not set")

    tmdb_path = Path("data/processed/tmdb_movies.csv")
    if not tmdb_path.exists():
        raise FileNotFoundError("Run step 1 first")

    df = pd.read_csv(tmdb_path)
    print(f"Loaded {len(df)} movies")

    # resume support — check for cached results
    cache_path = Path("data/raw/omdb_cache.csv")
    already_fetched = set()
    cached_results = []
    if cache_path.exists():
        cached_df = pd.read_csv(cache_path)
        already_fetched = set(cached_df["imdb_id"].tolist())
        cached_results = cached_df.to_dict("records")
        print(f"Resuming — {len(already_fetched)} already fetched")

    results = list(cached_results)
    new_fetches = 0
    for i, row in df.iterrows():
        imdb_id = row["imdb_id"]
        if pd.isna(imdb_id) or not str(imdb_id).startswith("tt"):
            continue
        if str(imdb_id) in already_fetched:
            continue

        omdb_data = fetch_omdb(str(imdb_id))
        if omdb_data:
            results.append(omdb_data)
        new_fetches += 1
        time.sleep(0.3)

        if new_fetches % 50 == 0:
            print(f"  fetched {new_fetches} new, {len(results)} total")
            pd.DataFrame(results).to_csv(cache_path, index=False)

    # save cache
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(cache_path, index=False)

    # merge with tmdb data
    omdb_df = pd.DataFrame(results)
    merged = df.merge(omdb_df, on="imdb_id", how="left")

    out_path = Path("data/processed/movies_tmdb_omdb.csv")
    merged.to_csv(out_path, index=False)
    print(f"Saved {out_path} — {merged.shape}")
    print(f"RT scores: {merged['rt_critic_score'].notna().sum()}, "
          f"Metacritic: {merged['metacritic_score'].notna().sum()}, "
          f"IMDB: {merged['omdb_imdb_rating'].notna().sum()}")


if __name__ == "__main__":
    main()
