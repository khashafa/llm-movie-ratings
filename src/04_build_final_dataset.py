"""Merge TMDB + OMDb + LLM ratings into one clean dataset with derived features."""

from pathlib import Path
import pandas as pd
import numpy as np


def budget_tier(b):
    if pd.isna(b) or b == 0:
        return "unknown"
    elif b < 5_000_000:
        return "low"
    elif b < 30_000_000:
        return "mid"
    elif b < 100_000_000:
        return "high"
    return "blockbuster"


def closest_source(row):
    """Which rating source does the LLM average align with most?"""
    scores = {}
    for name, col in [("imdb", "llm_vs_imdb"), ("rt_critic", "llm_vs_rt_critic"),
                       ("metacritic", "llm_vs_metacritic")]:
        val = row[col]
        if pd.notna(val):
            scores[name] = val
    return min(scores, key=scores.get) if scores else None


def main():
    input_path = Path("data/processed/movies_with_llm_ratings.csv")
    if not input_path.exists():
        raise FileNotFoundError("Run step 3 first")

    df = pd.read_csv(input_path)

    # drop movies missing LLM ratings
    df = df[df["llm_gpt_rating"].notna() & df["llm_claude_rating"].notna()].copy()
    df = df.reset_index(drop=True)
    print(f"{len(df)} movies with both LLM ratings")

    # derived features
    df["decade"] = (df["year"] // 10 * 10).astype("Int64")
    df["budget_tier"] = df["budget"].apply(budget_tier)
    df["is_adaptation"] = df["adaptation_type"].apply(
        lambda x: isinstance(x, str) and len(x.strip()) > 0
    )

    # normalize ratings to 0-10 scale
    df["rt_critic_normalized"] = df["rt_critic_score"] / 10
    df["metacritic_normalized"] = df["metacritic_score"] / 10
    df["imdb_rating_omdb"] = df["omdb_imdb_rating"]

    # LLM alignment
    df["llm_avg_rating"] = df[["llm_gpt_rating", "llm_claude_rating"]].mean(axis=1)
    df["llm_vs_imdb"] = (df["llm_avg_rating"] - df["imdb_rating_omdb"]).abs()
    df["llm_vs_rt_critic"] = (df["llm_avg_rating"] - df["rt_critic_normalized"]).abs()
    df["llm_vs_metacritic"] = (df["llm_avg_rating"] - df["metacritic_normalized"]).abs()
    df["llm_closest_to"] = df.apply(closest_source, axis=1)

    # genre dummies
    if "genres" in df.columns:
        all_genres = set()
        for g in df["genres"].dropna():
            all_genres.update(g.split("|"))
        for genre in sorted(all_genres):
            col_name = f"genre_{genre.lower().replace(' ', '_')}"
            df[col_name] = df["genres"].apply(
                lambda x: genre in str(x) if pd.notna(x) else False
            ).astype(int)

    # keyword count
    df["keyword_count"] = df["keywords"].apply(
        lambda x: len(str(x).split("|")) if pd.notna(x) and str(x).strip() else 0
    )

    out_path = Path("data/processed/final_dataset.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path} — {df.shape}")
    print(f"LLM closest to:\n{df['llm_closest_to'].value_counts()}")


if __name__ == "__main__":
    main()
