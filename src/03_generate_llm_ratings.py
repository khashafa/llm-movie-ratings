"""Have GPT and Claude rate each movie 1-10 based on title, year, and genre."""

import os
import time
import re
from pathlib import Path

import pandas as pd
from openai import OpenAI
import anthropic

from load_env import load_env
load_env()


GPT_MODEL = "gpt-5.4-mini"
CLAUDE_MODEL = "claude-haiku-4-5-20251001"


def build_prompt(title, year, genres):
    """Build the rating prompt — same across both models for consistency."""
    year_str = f" ({year})" if year else ""
    genre_str = f"\nGenres: {genres}" if genres else ""

    return (
        f"Rate the following movie on a scale of 1 to 10, where:\n"
        f"- 1 = terrible movie\n- 5 = average/mediocre\n- 10 = masterpiece\n\n"
        f"Movie: {title}{year_str}{genre_str}\n\n"
        f"Base your rating on the overall quality of the film — direction, writing, "
        f"acting, cultural impact, rewatchability, and your general assessment.\n\n"
        f"Return ONLY a single integer between 1 and 10, with no words or explanation."
    )


def extract_rating(raw):
    """Parse an integer 1-10 from model output."""
    if raw is None:
        return None
    match = re.search(r"\b(10|[1-9])\b", raw)
    return int(match.group(1)) if match else None


def call_gpt(client, prompt):
    resp = client.responses.create(
        model=GPT_MODEL, temperature=0.0, max_output_tokens=16,
        input=[
            {"role": "system", "content": "You output ONLY a single integer between 1 and 10. No words."},
            {"role": "user", "content": prompt},
        ],
    )
    return resp.output_text.strip()


def call_claude(client, prompt):
    resp = client.messages.create(
        model=CLAUDE_MODEL, max_tokens=16, temperature=0.0,
        system="You output ONLY a single integer between 1 and 10. No words.",
        messages=[{"role": "user", "content": prompt}],
    )
    if resp.content and hasattr(resp.content[0], "text"):
        return resp.content[0].text.strip()
    return ""


def main():
    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    if not openai_key or not anthropic_key:
        raise RuntimeError("Need both OPENAI_API_KEY and ANTHROPIC_API_KEY")

    gpt_client = OpenAI(api_key=openai_key)
    claude_client = anthropic.Anthropic(api_key=anthropic_key)

    input_path = Path("data/processed/movies_tmdb_omdb.csv")
    if not input_path.exists():
        raise FileNotFoundError("Run step 2 first")

    df = pd.read_csv(input_path)

    # only rate movies we can actually compare against
    df = df[
        df["omdb_imdb_rating"].notna() &
        (df["rt_critic_score"].notna() | df["metacritic_score"].notna())
    ].copy().reset_index(drop=True)
    print(f"Rating {len(df)} movies")

    # resume support
    output_path = Path("data/processed/movies_with_llm_ratings.csv")
    done_titles = set()
    existing = None
    if output_path.exists():
        existing = pd.read_csv(output_path)
        if "llm_gpt_rating" in existing.columns:
            done_titles = set(existing[existing["llm_gpt_rating"].notna()]["title"])
            print(f"Resuming — {len(done_titles)} already rated")

    gpt_ratings = []
    claude_ratings = []

    for i, row in df.iterrows():
        title = row["title"]

        # skip already rated (resume)
        if title in done_titles and existing is not None:
            match = existing[existing["title"] == title]
            if len(match) > 0:
                gpt_ratings.append(match.iloc[0].get("llm_gpt_rating"))
                claude_ratings.append(match.iloc[0].get("llm_claude_rating"))
                continue

        prompt = build_prompt(title, row.get("year"), row.get("genres", ""))

        # gpt
        try:
            gpt_score = extract_rating(call_gpt(gpt_client, prompt))
        except Exception as e:
            print(f"  [ERROR] {title} GPT: {e}")
            gpt_score = None

        time.sleep(0.15)

        # claude
        try:
            claude_score = extract_rating(call_claude(claude_client, prompt))
        except Exception as e:
            print(f"  [ERROR] {title} Claude: {e}")
            claude_score = None

        gpt_ratings.append(gpt_score)
        claude_ratings.append(claude_score)
        time.sleep(0.15)

        # checkpoint every 25
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(df)}")
            df_temp = df.iloc[:len(gpt_ratings)].copy()
            df_temp["llm_gpt_rating"] = gpt_ratings
            df_temp["llm_claude_rating"] = claude_ratings
            df_temp.to_csv(output_path, index=False)

    df["llm_gpt_rating"] = gpt_ratings
    df["llm_claude_rating"] = claude_ratings
    df.to_csv(output_path, index=False)

    print(f"\nSaved {output_path}")
    print(f"GPT rated: {df['llm_gpt_rating'].notna().sum()}/{len(df)}")
    print(f"Claude rated: {df['llm_claude_rating'].notna().sum()}/{len(df)}")
    print(f"GPT mean: {df['llm_gpt_rating'].mean():.2f}, Claude mean: {df['llm_claude_rating'].mean():.2f}")


if __name__ == "__main__":
    main()
