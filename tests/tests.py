"""
tests.py

Test suite for graph construction, similarity scoring, analysis, prediction, and data integrity.
"""

import os
import sys
import math
import networkx as nx
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from film import (Film, FilmGraph, compute_similarity, jaccard_similarity,
                  cosine_similarity_vectors, rating_proximity, load_film_graph)
from analysis import RatingAnalyzer, RatingPredictor


CSV_PATH = 'data/processed/final_dataset.csv'


@pytest.fixture(scope='session')
def film_graph():
    return load_film_graph(CSV_PATH, threshold=0.35)

@pytest.fixture(scope='session')
def analyzer(film_graph):
    return RatingAnalyzer(film_graph)

@pytest.fixture(scope='session')
def predictor(film_graph):
    pred = RatingPredictor(film_graph)
    pred.train()
    return pred


def make_row(**overrides):
    """Minimal row dict for constructing a test Film."""
    defaults = {
        'tmdb_id': '999', 'imdb_id': 'tt9999999', 'title': 'Test Movie',
        'release_date': '2020-01-01', 'year': '2020', 'genres': 'Action|Drama',
        'budget': '50000000', 'revenue': '200000000', 'runtime': '120',
        'vote_average': '7.5', 'vote_count': '5000', 'popularity': '30.0',
        'original_language': 'en', 'directors': 'Test Director',
        'cinematographers': 'Test DP', 'composers': 'Test Composer',
        'editors': 'Test Editor', 'top_cast': 'Actor A|Actor B',
        'production_companies': 'Studio X', 'keywords': 'hero|adventure|rescue',
        'is_franchise': 'False', 'franchise_name': '', 'adaptation_type': '',
        'overview': 'A test movie.', 'omdb_imdb_rating': '7.0',
        'omdb_imdb_votes': '100000', 'rt_critic_score': '80',
        'metacritic_score': '70', 'mpaa_rating': 'PG-13', 'awards': '',
        'box_office_omdb': '100000000', 'llm_gpt_rating': '8.0',
        'llm_claude_rating': '7.5', 'decade': '2020', 'budget_tier': 'mid',
        'is_adaptation': 'False', 'rt_critic_normalized': '8.0',
        'metacritic_normalized': '7.0', 'imdb_rating_omdb': '7.0',
        'llm_avg_rating': '7.75', 'llm_vs_imdb': '0.75',
        'llm_vs_rt_critic': '-0.25', 'llm_vs_metacritic': '0.75',
        'llm_closest_to': 'imdb', 'keyword_count': '3',
    }
    for col in Film.GENRE_COLUMNS:
        gn = col.replace('genre_', '')
        defaults[col] = '1' if gn in ('action', 'drama') else '0'
    defaults.update(overrides)
    return defaults


# ── Film class ──

class TestFilm:
    def test_construction(self):
        f = Film(make_row())
        assert f.title == 'Test Movie'
        assert f.year == 2020
        assert f.llm_gpt == 8.0

    def test_genres_parsed(self):
        f = Film(make_row(genres='Comedy|Horror|Thriller'))
        assert f.genres == ['Comedy', 'Horror', 'Thriller']

    def test_empty_genres(self):
        assert Film(make_row(genres='')).genres == []

    def test_genre_vector_length(self):
        assert len(Film(make_row()).genre_vector()) == len(Film.GENRE_COLUMNS)

    def test_genre_vector_values(self):
        vec = Film(make_row()).genre_vector()
        assert vec[Film.GENRE_COLUMNS.index('genre_action')] == 1
        assert vec[Film.GENRE_COLUMNS.index('genre_drama')] == 1

    def test_crew_set(self):
        f = Film(make_row(directors='Nolan', cinematographers='Hoytema',
                          composers='Zimmer', editors='Smith'))
        assert f.crew_set() == {'Nolan', 'Hoytema', 'Zimmer', 'Smith'}

    def test_rating_dict_keys(self):
        rd = Film(make_row()).rating_dict()
        assert all(k in rd for k in ['IMDB', 'GPT', 'Claude', 'LLM Avg'])

    def test_franchise_flag(self):
        f = Film(make_row(is_franchise='True', franchise_name='MCU'))
        assert f.is_franchise and f.franchise_name == 'MCU'

    def test_adaptation_flag(self):
        f = Film(make_row(is_adaptation='True', adaptation_type='based on novel or book'))
        assert f.is_adaptation and f.adaptation_type == 'based on novel or book'

    def test_missing_rt_score(self):
        assert Film(make_row(rt_critic_normalized='')).rt_critic is None

    def test_repr(self):
        assert 'Test Movie' in repr(Film(make_row()))

    def test_invalid_budget(self):
        assert Film(make_row(budget='invalid')).budget == 0


# ── similarity ──

class TestSimilarity:
    def test_jaccard_identical(self):
        assert jaccard_similarity({'a', 'b'}, {'a', 'b'}) == 1.0

    def test_jaccard_disjoint(self):
        assert jaccard_similarity({'a'}, {'b'}) == 0.0

    def test_jaccard_partial(self):
        assert abs(jaccard_similarity({'a', 'b', 'c'}, {'b', 'c', 'd'}) - 0.5) < 0.001

    def test_jaccard_empty(self):
        assert jaccard_similarity(set(), set()) == 0.0

    def test_cosine_identical(self):
        assert abs(cosine_similarity_vectors([1, 2, 3], [1, 2, 3]) - 1.0) < 0.001

    def test_cosine_orthogonal(self):
        assert abs(cosine_similarity_vectors([1, 0], [0, 1])) < 0.001

    def test_cosine_zero(self):
        assert cosine_similarity_vectors([0, 0], [1, 2]) == 0.0

    def test_rating_proximity_identical(self):
        f = Film(make_row())
        assert abs(rating_proximity(f, f) - 1.0) < 0.001

    def test_rating_proximity_different(self):
        a = Film(make_row(imdb_rating_omdb='9.0', llm_avg_rating='9.0',
                          rt_critic_normalized='9.0', metacritic_normalized='9.0'))
        b = Film(make_row(imdb_rating_omdb='3.0', llm_avg_rating='3.0',
                          rt_critic_normalized='3.0', metacritic_normalized='3.0'))
        assert rating_proximity(a, b) < 0.5

    def test_composite_same_film(self):
        f = Film(make_row())
        assert compute_similarity(f, f) > 0.9

    def test_composite_range(self):
        a = Film(make_row(title='A'))
        b = Film(make_row(title='B', genres='Comedy', keywords='funny|joke'))
        assert 0.0 <= compute_similarity(a, b) <= 1.0

    def test_franchise_bonus(self):
        a = Film(make_row(is_franchise='True', franchise_name='MCU'))
        same = Film(make_row(is_franchise='True', franchise_name='MCU'))
        diff = Film(make_row(is_franchise='True', franchise_name='DCU'))
        assert compute_similarity(a, same) > compute_similarity(a, diff)


# ── graph ──

class TestFilmGraph:
    def test_node_count(self, film_graph):
        assert film_graph.graph.number_of_nodes() == 692

    def test_has_edges(self, film_graph):
        assert film_graph.graph.number_of_edges() > 0

    def test_lookup_by_title(self, film_graph):
        sw = film_graph.get_film('Star Wars')
        assert sw is not None and sw.year == 1977

    def test_lookup_case_insensitive(self, film_graph):
        assert film_graph.get_film('star wars').tmdb_id == film_graph.get_film('STAR WARS').tmdb_id

    def test_lookup_by_id(self, film_graph):
        assert film_graph.get_film(11) is not None

    def test_lookup_missing(self, film_graph):
        assert film_graph.get_film('zzznonexistent999') is None

    def test_neighbors_sorted(self, film_graph):
        sw = film_graph.get_film('Star Wars')
        if sw:
            scores = [s for _, s in film_graph.neighbors(sw.tmdb_id, 10)]
            assert scores == sorted(scores, reverse=True)

    def test_neighbors_are_films(self, film_graph):
        sw = film_graph.get_film('Star Wars')
        if sw:
            for film, score in film_graph.neighbors(sw.tmdb_id, 5):
                assert isinstance(film, Film) and 0.0 <= score <= 1.0

    def test_shortest_path(self, film_graph):
        sw = film_graph.get_film('Star Wars')
        nemo = film_graph.get_film('Finding Nemo')
        if sw and nemo:
            path = film_graph.shortest_path(sw.tmdb_id, nemo.tmdb_id)
            if path:
                assert path[0].tmdb_id == sw.tmdb_id
                assert path[-1].tmdb_id == nemo.tmdb_id

    def test_stats_keys(self, film_graph):
        for key in ['nodes', 'edges', 'density', 'components', 'avg_degree', 'avg_clustering']:
            assert key in film_graph.graph_stats()

    def test_filter_by_attribute(self, film_graph):
        bb = film_graph.films_by_attribute('budget_tier', 'blockbuster')
        assert all(f.budget_tier == 'blockbuster' for f in bb)

    def test_edge_weights_valid(self, film_graph):
        for u, v, data in film_graph.graph.edges(data=True):
            assert 0.0 <= data['weight'] <= 1.0

    def test_no_self_loops(self, film_graph):
        assert nx.number_of_selfloops(film_graph.graph) == 0


# ── analyzer ──

class TestRatingAnalyzer:
    def test_alignment_sums(self, analyzer):
        total = sum(v['count'] for v in analyzer.overall_alignment().values())
        assert total == len(analyzer.films)

    def test_alignment_pct(self, analyzer):
        total_pct = sum(v['pct'] for v in analyzer.overall_alignment().values())
        assert abs(total_pct - 100.0) < 1.0

    def test_budget_breakdown(self, analyzer):
        by_budget = analyzer.alignment_by('budget_tier')
        assert 'blockbuster' in by_budget and 'low' in by_budget

    def test_gpt_vs_claude_sums(self, analyzer):
        gvc = analyzer.gpt_vs_claude()
        assert gvc['gpt_higher_count'] + gvc['claude_higher_count'] + gvc['same_count'] == len(analyzer.films)

    def test_genre_breakdown(self, analyzer):
        by_genre = analyzer.alignment_by_genre()
        assert len(by_genre) > 0
        for data in by_genre.values():
            assert data['count'] > 0

    def test_divergences_sorted(self, analyzer):
        divs = analyzer.biggest_divergences('imdb', 10)
        diffs = [abs(d) for _, _, _, d in divs]
        assert diffs == sorted(diffs, reverse=True)

    def test_franchise_analysis(self, analyzer):
        fr = analyzer.franchise_analysis()
        assert fr['franchise']['count'] > 0 and fr['non_franchise']['count'] > 0

    def test_full_report(self, analyzer):
        report = analyzer.full_report()
        for key in ['overall_alignment', 'gpt_vs_claude', 'by_budget', 'by_genre']:
            assert key in report


# ── predictor ──

class TestRatingPredictor:
    def test_classifier_accuracy(self, predictor):
        assert predictor.classifier_accuracy > 0.3

    def test_regressor_mae(self, predictor):
        assert predictor.regressor_mae < 3.0

    def test_feature_importances(self, predictor):
        assert len(predictor.feature_importances) > 0

    def test_predict_alignment(self, predictor, film_graph):
        sw = film_graph.get_film('Star Wars')
        if sw:
            result = predictor.predict_alignment(sw)
            assert result['predicted_alignment'] in ['imdb', 'rt_critic', 'metacritic']
            assert abs(sum(result['probabilities'].values()) - 1.0) < 0.01

    def test_predict_rating_range(self, predictor, film_graph):
        sw = film_graph.get_film('Star Wars')
        if sw:
            assert 0.0 <= predictor.predict_rating(sw)['predicted_llm_avg'] <= 10.0

    def test_predict_from_features(self, predictor):
        result = predictor.predict_from_features(
            runtime=150, year=2022, budget_tier='blockbuster',
            is_franchise=True, genres=['action', 'science_fiction'],
            imdb_rating=6.5, rt_critic=4.0, metacritic=5.0)
        assert 0.0 <= result['predicted_rating'] <= 10.0

    def test_predict_unusual_genres(self, predictor):
        result = predictor.predict_from_features(genres=['horror', 'comedy', 'romance'])
        assert result['predicted_alignment'] in ['imdb', 'rt_critic', 'metacritic']


# ── data integrity ──

class TestDataPipeline:
    def test_csv_exists(self):
        assert os.path.exists(CSV_PATH)

    def test_film_count(self, film_graph):
        assert len(film_graph.films) == 692

    def test_unique_ids(self, film_graph):
        ids = [f.tmdb_id for f in film_graph.films]
        assert len(ids) == len(set(ids))

    def test_all_have_llm_ratings(self, film_graph):
        for f in film_graph.films:
            assert f.llm_gpt > 0 and f.llm_claude > 0

    def test_ratings_in_range(self, film_graph):
        for f in film_graph.films:
            assert 0.0 <= f.imdb_rating <= 10.0
            assert 0.0 <= f.llm_gpt <= 10.0
            assert 0.0 <= f.llm_claude <= 10.0

    def test_closest_valid(self, film_graph):
        for f in film_graph.films:
            assert f.llm_closest_to in {'imdb', 'rt_critic', 'metacritic'}

    def test_decades_valid(self, film_graph):
        for f in film_graph.films:
            assert f.decade % 10 == 0 and 1920 <= f.decade <= 2030

    def test_genre_flags_match(self, film_graph):
        for f in film_graph.films:
            for genre in f.genres:
                assert f.genre_flags.get(genre.lower().replace(' ', '_'), 0) == 1


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
