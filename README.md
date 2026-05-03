# LLM Movie Ratings

How do AI models rate movies compared to critics and audiences?

This project analyzes 692 films rated by GPT-5.4 Mini and Claude Haiku 4.5 alongside IMDB, Rotten Tomatoes, and Metacritic scores. It builds a similarity graph connecting films and uses machine learning to predict LLM rating behavior based on film features.

## Key Findings

- LLMs align with IMDB (audience consensus) 52% of the time, RT critics 26%, Metacritic 22%
- GPT rates higher than Claude 49% of the time, with an average rating of 7.24 vs 6.89
- Low budget films align more with critics (43% RT) while blockbusters lean audience (56% IMDB)
- Top features driving LLM alignment: Metacritic score, RT critic score, release year, IMDB rating, popularity

## Graph Structure

Films are nodes (692 total). Edges connect films with composite similarity above 0.35, resulting in ~49,000 edges in a single connected component. Similarity is weighted across genre cosine similarity (25%), keyword Jaccard overlap (25%), rating proximity (20%), crew overlap for directors/DPs/composers/editors (15%), decade proximity (10%), and shared franchise membership (5%).

The graph reveals clusters invisible in flat data. Star Wars connects to Empire Strikes Back (0.68), Return of the Jedi (0.62), and Superman (0.56) through shared crew, keywords, and genre. Films that share a cinematographer or composer but have no genre overlap still surface as neighbors.

## Data Sources

- **TMDB API** — metadata, crew, keywords, genre, franchise info for 692 films
- **OMDb API** — IMDB ratings, Rotten Tomatoes critic scores, Metacritic scores
- **LLM Pipeline** — GPT-5.4 Mini and Claude Haiku 4.5 each rated all 692 films on a 1-10 scale

## Project Structure

```
llm-movie-ratings/
├── README.md
├── requirements.txt
├── .env                            # API keys (not in repo)
├── .env.example
├── .gitignore
├── src/
│   ├── load_env.py                 # Environment variable loader
│   ├── 01_fetch_tmdb_movies.py     # Step 1: TMDB metadata
│   ├── 02_fetch_omdb_ratings.py    # Step 2: OMDb ratings
│   ├── 03_generate_llm_ratings.py  # Step 3: LLM ratings
│   ├── 04_build_final_dataset.py   # Step 4: Merge + features
│   ├── film.py                     # Film and FilmGraph classes
│   ├── analysis.py                 # RatingAnalyzer and RatingPredictor
│   └── app.py                      # Streamlit interface
├── data/
│   ├── raw/                        # Raw API responses
│   └── processed/
│       └── final_dataset.csv       # Final 692-film dataset
└── tests/
    └── tests.py                    # 64 tests
```

## Classes

- **Film** — represents a single movie with all metadata, ratings from 5 sources, genre flags, and crew lists. Parses from CSV row dict. Methods for genre vectors, crew sets, and rating comparison.
- **FilmGraph** — loads all Films, builds a NetworkX graph with similarity edges. Supports lookup by title/ID, neighbor queries, shortest path, subgraph extraction, and graph statistics.
- **RatingAnalyzer** — computes alignment breakdowns by genre, budget tier, decade, franchise status, and adaptation type. Compares GPT vs Claude tendencies. Finds biggest LLM-human divergences.
- **RatingPredictor** — trains Random Forest models to predict which rating source an LLM aligns with (59% accuracy, 3-class) and to predict the actual LLM rating. Reports feature importances.

## Four Interaction Modes (Streamlit)

1. **Film Lookup** — search any film, see all ratings side by side, most similar films in the graph, and model prediction
2. **Graph Explorer** — network stats, most connected films, shortest path between any two films, subgraph analysis by attribute
3. **Pattern Finder** — alignment breakdowns by genre/budget/decade, GPT vs Claude comparison, franchise vs original analysis, biggest divergences
4. **Rating Predictor** — input film features (runtime, budget, genres, human ratings) and predict how an LLM would rate it and which source it would align with

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
# Launch the Streamlit app
streamlit run src/app.py

# Run tests
pytest tests/tests.py -v

# Run analysis standalone
python src/analysis.py
```

## Rebuilding the Dataset (optional)

The dataset is already built and included. To rebuild from scratch you need API keys in `.env`:

```bash
python src/01_fetch_tmdb_movies.py
python src/02_fetch_omdb_ratings.py
python src/03_generate_llm_ratings.py
python src/04_build_final_dataset.py
```
