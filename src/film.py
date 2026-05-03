"""
film.py

Film class and FilmGraph for building a similarity network of movies.
"""

import csv
import math
import networkx as nx


class Film:
    """Represents a single film with metadata and ratings from multiple sources."""

    GENRE_COLUMNS = [
        'genre_action', 'genre_adventure', 'genre_animation', 'genre_comedy',
        'genre_crime', 'genre_documentary', 'genre_drama', 'genre_family',
        'genre_fantasy', 'genre_history', 'genre_horror', 'genre_music',
        'genre_mystery', 'genre_romance', 'genre_science_fiction',
        'genre_tv_movie', 'genre_thriller', 'genre_war', 'genre_western'
    ]

    def __init__(self, row):
        """Initialize from a csv.DictReader row."""
        self.tmdb_id = int(row['tmdb_id'])
        self.imdb_id = row['imdb_id']
        self.title = row['title']
        self.year = int(row['year'])
        self.release_date = row['release_date']
        self.overview = row.get('overview', '')

        # pipe-delimited fields
        self.genres = self._split(row['genres'])
        self.directors = self._split(row['directors'])
        self.cinematographers = self._split(row['cinematographers'])
        self.composers = self._split(row['composers'])
        self.editors = self._split(row['editors'])
        self.top_cast = self._split(row['top_cast'])
        self.production_companies = self._split(row['production_companies'])
        self.keywords = self._split(row['keywords'])

        # numbers
        self.budget = self._int_or(row['budget'], 0)
        self.revenue = self._int_or(row['revenue'], 0)
        self.runtime = self._int_or(row['runtime'], 0)
        self.vote_average = self._float_or(row['vote_average'], 0.0)
        self.vote_count = self._int_or(row['vote_count'], 0)
        self.popularity = self._float_or(row['popularity'], 0.0)
        self.keyword_count = self._int_or(row['keyword_count'], 0)

        # categories
        self.budget_tier = row.get('budget_tier', 'unknown')
        self.decade = self._int_or(row['decade'], 0)
        self.is_franchise = row.get('is_franchise', 'False') == 'True'
        self.franchise_name = row.get('franchise_name') or None
        self.is_adaptation = row.get('is_adaptation', 'False') == 'True'
        self.adaptation_type = row.get('adaptation_type') or None
        self.mpaa_rating = row.get('mpaa_rating', '')
        self.original_language = row.get('original_language', 'en')

        # human ratings
        self.imdb_rating = self._float_or(row['imdb_rating_omdb'], 0.0)
        self.rt_critic = self._float_or_none(row.get('rt_critic_normalized'))
        self.metacritic = self._float_or_none(row.get('metacritic_normalized'))

        # llm ratings
        self.llm_gpt = self._float_or(row['llm_gpt_rating'], 0.0)
        self.llm_claude = self._float_or(row['llm_claude_rating'], 0.0)
        self.llm_avg = self._float_or(row['llm_avg_rating'], 0.0)
        self.llm_closest_to = row.get('llm_closest_to', '')

        # deltas
        self.llm_vs_imdb = self._float_or(row.get('llm_vs_imdb'), 0.0)
        self.llm_vs_rt_critic = self._float_or(row.get('llm_vs_rt_critic'), 0.0)
        self.llm_vs_metacritic = self._float_or(row.get('llm_vs_metacritic'), 0.0)

        # genre flags
        self.genre_flags = {}
        for col in self.GENRE_COLUMNS:
            self.genre_flags[col.replace('genre_', '')] = int(row.get(col, 0))

    def _split(self, val, sep='|'):
        if not val or val.strip() == '':
            return []
        return [x.strip() for x in val.split(sep) if x.strip()]

    def _float_or(self, val, default):
        try:
            return float(val)
        except (ValueError, TypeError):
            return default

    def _float_or_none(self, val):
        try:
            return float(val)
        except (ValueError, TypeError):
            return None

    def _int_or(self, val, default):
        try:
            return int(float(val))
        except (ValueError, TypeError):
            return default

    def genre_vector(self):
        """Binary vector of genre flags, consistent order."""
        return [self.genre_flags.get(c.replace('genre_', ''), 0) for c in self.GENRE_COLUMNS]

    def crew_set(self):
        """All crew as a set (directors, DPs, composers, editors)."""
        return set(self.directors + self.cinematographers + self.composers + self.editors)

    def rating_dict(self):
        """All ratings in a dict for easy comparison."""
        return {
            'IMDB': self.imdb_rating, 'RT Critic': self.rt_critic,
            'Metacritic': self.metacritic, 'GPT': self.llm_gpt,
            'Claude': self.llm_claude, 'LLM Avg': self.llm_avg,
        }

    def __repr__(self):
        return f"Film('{self.title}', {self.year})"

    def __str__(self):
        return f"{self.title} ({self.year})"


# ── similarity functions ──

def jaccard_similarity(set_a, set_b):
    """Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)


def cosine_similarity_vectors(vec_a, vec_b):
    """Cosine similarity between two numeric vectors."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a * a for a in vec_a))
    mag_b = math.sqrt(sum(b * b for b in vec_b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


def rating_proximity(film_a, film_b):
    """How similarly two films are rated across all sources (0-1)."""
    pairs = [
        (film_a.imdb_rating, film_b.imdb_rating),
        (film_a.llm_avg, film_b.llm_avg),
    ]
    if film_a.rt_critic is not None and film_b.rt_critic is not None:
        pairs.append((film_a.rt_critic, film_b.rt_critic))
    if film_a.metacritic is not None and film_b.metacritic is not None:
        pairs.append((film_a.metacritic, film_b.metacritic))
    if not pairs:
        return 0.0
    return sum(1.0 - abs(a - b) / 10.0 for a, b in pairs) / len(pairs)


def compute_similarity(film_a, film_b):
    """
    Composite similarity between two films.
    Genre 25%, keywords 25%, ratings 20%, crew 15%, decade 10%, franchise 5%.
    """
    genre_sim = cosine_similarity_vectors(film_a.genre_vector(), film_b.genre_vector())
    kw_sim = jaccard_similarity(set(film_a.keywords), set(film_b.keywords))
    crew_sim = jaccard_similarity(film_a.crew_set(), film_b.crew_set())
    rate_sim = rating_proximity(film_a, film_b)
    decade_sim = max(0.0, 1.0 - abs(film_a.decade - film_b.decade) / 50.0)

    franchise_sim = 0.0
    if (film_a.is_franchise and film_b.is_franchise
            and film_a.franchise_name and film_b.franchise_name
            and film_a.franchise_name == film_b.franchise_name):
        franchise_sim = 1.0

    score = (0.25 * genre_sim + 0.25 * kw_sim + 0.15 * crew_sim +
             0.20 * rate_sim + 0.10 * decade_sim + 0.05 * franchise_sim)
    return round(score, 4)


# ── graph ──

class FilmGraph:
    """NetworkX graph where films are nodes and edges represent similarity."""

    def __init__(self, csv_path, threshold=0.35):
        self.threshold = threshold
        self.films = self._load_films(csv_path)
        self.film_index = {f.tmdb_id: f for f in self.films}
        self.title_index = {f.title.lower(): f for f in self.films}
        self.graph = self._build_graph()

    def _load_films(self, csv_path):
        films = []
        with open(csv_path, 'r', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                films.append(Film(row))
        return films

    def _build_graph(self):
        G = nx.Graph()
        for film in self.films:
            G.add_node(film.tmdb_id, title=film.title, year=film.year,
                       genres=film.genres, llm_avg=film.llm_avg,
                       imdb=film.imdb_rating, llm_closest=film.llm_closest_to,
                       budget_tier=film.budget_tier, decade=film.decade,
                       is_franchise=film.is_franchise)

        n = len(self.films)
        for i in range(n):
            for j in range(i + 1, n):
                sim = compute_similarity(self.films[i], self.films[j])
                if sim >= self.threshold:
                    G.add_edge(self.films[i].tmdb_id, self.films[j].tmdb_id, weight=sim)
        return G

    def get_film(self, identifier):
        """Look up by tmdb_id (int), title (str), or imdb_id (str)."""
        if isinstance(identifier, int):
            return self.film_index.get(identifier)
        if isinstance(identifier, str):
            lower = identifier.lower()
            if lower in self.title_index:
                return self.title_index[lower]
            matches = [f for f in self.films if lower in f.title.lower()]
            if matches:
                return matches[0]
            for f in self.films:
                if f.imdb_id == identifier:
                    return f
        return None

    def neighbors(self, tmdb_id, top_n=10):
        """Most similar films, sorted by weight descending."""
        if tmdb_id not in self.graph:
            return []
        edges = self.graph.edges(tmdb_id, data=True)
        nbs = [(self.film_index[nbr], data['weight']) for _, nbr, data in edges]
        nbs.sort(key=lambda x: x[1], reverse=True)
        return nbs[:top_n]

    def shortest_path(self, id_a, id_b):
        """Shortest path between two films, or None."""
        try:
            return [self.film_index[tid] for tid in nx.shortest_path(self.graph, id_a, id_b)]
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return None

    def graph_stats(self):
        """Summary stats."""
        G = self.graph
        degrees = [d for _, d in G.degree()]
        return {
            'nodes': G.number_of_nodes(),
            'edges': G.number_of_edges(),
            'density': round(nx.density(G), 4),
            'components': nx.number_connected_components(G),
            'avg_degree': round(sum(degrees) / len(degrees), 2) if degrees else 0,
            'avg_clustering': round(nx.average_clustering(G), 4),
        }

    def films_by_attribute(self, attribute, value):
        """Filter films by attribute value."""
        return [f for f in self.films if getattr(f, attribute, None) == value]

    def subgraph_by_attribute(self, attribute, value):
        """Subgraph of films matching an attribute."""
        ids = [f.tmdb_id for f in self.films if getattr(f, attribute, None) == value]
        return self.graph.subgraph(ids)


def load_film_graph(csv_path='data/processed/final_dataset.csv', threshold=0.35):
    return FilmGraph(csv_path, threshold=threshold)


if __name__ == '__main__':
    fg = load_film_graph('data/processed/final_dataset.csv')
    stats = fg.graph_stats()
    print(f"Graph: {stats['nodes']} films, {stats['edges']} edges")
    print(f"Density: {stats['density']}, Components: {stats['components']}")
    print(f"Avg degree: {stats['avg_degree']}, Avg clustering: {stats['avg_clustering']}")

    sw = fg.get_film('Star Wars')
    if sw:
        print(f"\nNeighbors of {sw}:")
        for film, sim in fg.neighbors(sw.tmdb_id, 5):
            print(f"  {film} — similarity: {sim:.3f}")
