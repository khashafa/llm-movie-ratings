"""
analysis.py

RatingAnalyzer for stats on LLM vs human ratings.
RatingPredictor for predicting LLM behavior from film features.
"""

from collections import defaultdict

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

from film import Film, FilmGraph, load_film_graph


class RatingAnalyzer:
    """Analyzes how LLMs rate movies compared to critics and audiences."""

    def __init__(self, film_graph):
        self.fg = film_graph
        self.films = film_graph.films

    def overall_alignment(self):
        """How often LLM aligns with each source."""
        counts = defaultdict(int)
        for f in self.films:
            counts[f.llm_closest_to] += 1
        total = len(self.films)
        return {src: {'count': c, 'pct': round(100 * c / total, 1)}
                for src, c in sorted(counts.items(), key=lambda x: -x[1])}

    def alignment_by(self, attribute):
        """Break down alignment by a categorical attribute."""
        groups = defaultdict(lambda: defaultdict(int))
        totals = defaultdict(int)

        for f in self.films:
            val = getattr(f, attribute, None) or 'None'
            groups[val][f.llm_closest_to] += 1
            totals[val] += 1

        result = {}
        for val in sorted(groups.keys(), key=str):
            result[val] = {
                'total': totals[val],
                'alignment': dict(groups[val]),
                'pct': {src: round(100 * cnt / totals[val], 1)
                        for src, cnt in groups[val].items()}
            }
        return result

    def alignment_by_genre(self):
        """Alignment breakdown per genre."""
        genre_data = defaultdict(lambda: {'films': [], 'alignment': defaultdict(int)})

        for f in self.films:
            for genre in f.genres:
                genre_data[genre]['films'].append(f)
                genre_data[genre]['alignment'][f.llm_closest_to] += 1

        result = {}
        for genre in sorted(genre_data.keys()):
            data = genre_data[genre]
            films = data['films']
            n = len(films)
            rt_films = [f for f in films if f.rt_critic is not None]
            result[genre] = {
                'count': n,
                'alignment': dict(data['alignment']),
                'pct': {s: round(100 * c / n, 1) for s, c in data['alignment'].items()},
                'avg_llm': round(sum(f.llm_avg for f in films) / n, 2),
                'avg_imdb': round(sum(f.imdb_rating for f in films) / n, 2),
                'avg_rt': round(sum(f.rt_critic for f in rt_films) / max(1, len(rt_films)), 2),
            }
        return result

    def gpt_vs_claude(self):
        """Compare GPT and Claude rating tendencies."""
        gpt_higher = claude_higher = same = 0
        diffs = []
        for f in self.films:
            diff = f.llm_gpt - f.llm_claude
            diffs.append(diff)
            if diff > 0: gpt_higher += 1
            elif diff < 0: claude_higher += 1
            else: same += 1

        total = len(self.films)
        return {
            'gpt_higher_count': gpt_higher, 'gpt_higher_pct': round(100 * gpt_higher / total, 1),
            'claude_higher_count': claude_higher, 'claude_higher_pct': round(100 * claude_higher / total, 1),
            'same_count': same, 'same_pct': round(100 * same / total, 1),
            'avg_diff': round(sum(diffs) / total, 3),
            'avg_gpt': round(sum(f.llm_gpt for f in self.films) / total, 2),
            'avg_claude': round(sum(f.llm_claude for f in self.films) / total, 2),
        }

    def avg_ratings_by(self, attribute):
        """Average ratings from all sources grouped by attribute."""
        groups = defaultdict(list)
        for f in self.films:
            groups[getattr(f, attribute, None) or 'None'].append(f)

        result = {}
        for val in sorted(groups.keys(), key=str):
            films = groups[val]
            n = len(films)
            rt_films = [f for f in films if f.rt_critic is not None]
            mc_films = [f for f in films if f.metacritic is not None]
            result[val] = {
                'count': n,
                'avg_imdb': round(sum(f.imdb_rating for f in films) / n, 2),
                'avg_rt': round(sum(f.rt_critic for f in rt_films) / max(1, len(rt_films)), 2),
                'avg_metacritic': round(sum(f.metacritic for f in mc_films) / max(1, len(mc_films)), 2),
                'avg_gpt': round(sum(f.llm_gpt for f in films) / n, 2),
                'avg_claude': round(sum(f.llm_claude for f in films) / n, 2),
                'avg_llm': round(sum(f.llm_avg for f in films) / n, 2),
            }
        return result

    def biggest_divergences(self, source='imdb', top_n=20):
        """Films where LLM diverges most from a human source."""
        results = []
        for f in self.films:
            if source == 'imdb':
                human = f.imdb_rating
            elif source == 'rt_critic':
                human = f.rt_critic
                if human is None: continue
            elif source == 'metacritic':
                human = f.metacritic
                if human is None: continue
            else:
                continue
            results.append((f, f.llm_avg, human, f.llm_avg - human))

        results.sort(key=lambda x: abs(x[3]), reverse=True)
        return results[:top_n]

    def franchise_analysis(self):
        """Compare franchise vs non-franchise films."""
        def stats(films):
            n = len(films)
            if n == 0: return {}
            alignment = defaultdict(int)
            for f in films:
                alignment[f.llm_closest_to] += 1
            return {
                'count': n,
                'avg_llm': round(sum(f.llm_avg for f in films) / n, 2),
                'avg_imdb': round(sum(f.imdb_rating for f in films) / n, 2),
                'avg_llm_vs_imdb': round(sum(f.llm_vs_imdb for f in films) / n, 3),
                'alignment': {k: round(100 * v / n, 1) for k, v in alignment.items()},
            }
        return {
            'franchise': stats([f for f in self.films if f.is_franchise]),
            'non_franchise': stats([f for f in self.films if not f.is_franchise]),
        }

    def adaptation_analysis(self):
        """LLM patterns by adaptation type."""
        groups = defaultdict(list)
        for f in self.films:
            key = f.adaptation_type if f.is_adaptation and f.adaptation_type else 'original'
            groups[key].append(f)

        result = {}
        for atype in sorted(groups.keys()):
            films = groups[atype]
            n = len(films)
            alignment = defaultdict(int)
            for f in films:
                alignment[f.llm_closest_to] += 1
            result[atype] = {
                'count': n,
                'avg_llm': round(sum(f.llm_avg for f in films) / n, 2),
                'avg_imdb': round(sum(f.imdb_rating for f in films) / n, 2),
                'alignment': {k: round(100 * v / n, 1) for k, v in alignment.items()},
            }
        return result

    def full_report(self):
        """Everything in one dict."""
        return {
            'overall_alignment': self.overall_alignment(),
            'gpt_vs_claude': self.gpt_vs_claude(),
            'by_budget': self.alignment_by('budget_tier'),
            'by_decade': self.alignment_by('decade'),
            'by_genre': self.alignment_by_genre(),
            'by_franchise': self.franchise_analysis(),
            'by_adaptation': self.adaptation_analysis(),
            'biggest_divergences_imdb': [
                (str(f), llm, human, diff)
                for f, llm, human, diff in self.biggest_divergences('imdb', 10)
            ],
        }


class RatingPredictor:
    """Predicts LLM rating behavior from film features using random forests."""

    BUDGET_TIER_MAP = {'unknown': 0, 'low': 1, 'mid': 2, 'high': 3, 'blockbuster': 4}

    def __init__(self, film_graph):
        self.fg = film_graph
        self.classifier = None
        self.regressor = None
        self.label_encoder = LabelEncoder()
        self.feature_names = []
        self.classifier_accuracy = 0.0
        self.regressor_mae = 0.0
        self.regressor_r2 = 0.0
        self.feature_importances = {}

    def _extract_features(self, film):
        """Feature vector from a Film object."""
        return [
            film.runtime, film.year,
            self.BUDGET_TIER_MAP.get(film.budget_tier, 0),
            1 if film.is_franchise else 0,
            1 if film.is_adaptation else 0,
            film.keyword_count, film.vote_count, film.popularity,
            film.imdb_rating,
            film.rt_critic if film.rt_critic is not None else 0.0,
            film.metacritic if film.metacritic is not None else 0.0,
        ] + film.genre_vector()

    def _get_feature_names(self):
        return [
            'runtime', 'year', 'budget_tier_encoded', 'is_franchise',
            'is_adaptation', 'keyword_count', 'vote_count', 'popularity',
            'imdb_rating', 'rt_critic', 'metacritic',
        ] + [c.replace('genre_', '') for c in Film.GENRE_COLUMNS]

    def train(self, test_size=0.2, random_state=42):
        """Train alignment classifier and rating regressor."""
        self.feature_names = self._get_feature_names()

        X, y_class, y_reg = [], [], []
        for f in self.fg.films:
            X.append(self._extract_features(f))
            y_class.append(f.llm_closest_to)
            y_reg.append(f.llm_avg)

        y_class_enc = self.label_encoder.fit_transform(y_class)

        X_train, X_test, yc_train, yc_test = train_test_split(
            X, y_class_enc, test_size=test_size, random_state=random_state, stratify=y_class_enc)
        _, _, yr_train, yr_test = train_test_split(
            X, y_reg, test_size=test_size, random_state=random_state)

        self.classifier = RandomForestClassifier(n_estimators=100, random_state=random_state, max_depth=15)
        self.classifier.fit(X_train, yc_train)
        self.classifier_accuracy = accuracy_score(yc_test, self.classifier.predict(X_test))

        self.regressor = RandomForestRegressor(n_estimators=100, random_state=random_state, max_depth=15)
        self.regressor.fit(X_train, yr_train)
        yr_pred = self.regressor.predict(X_test)
        self.regressor_mae = mean_absolute_error(yr_test, yr_pred)
        self.regressor_r2 = r2_score(yr_test, yr_pred)

        self.feature_importances = {
            name: round(imp, 4)
            for name, imp in sorted(zip(self.feature_names, self.classifier.feature_importances_), key=lambda x: -x[1])
        }

        return {
            'classifier_accuracy': round(self.classifier_accuracy, 3),
            'regressor_mae': round(self.regressor_mae, 3),
            'regressor_r2': round(self.regressor_r2, 3),
            'top_features': dict(list(self.feature_importances.items())[:10]),
        }

    def predict_alignment(self, film):
        """Predict which source an LLM would align with."""
        features = [self._extract_features(film)]
        pred = self.classifier.predict(features)[0]
        proba = self.classifier.predict_proba(features)[0]
        label = self.label_encoder.inverse_transform([pred])[0]
        return {
            'predicted_alignment': label,
            'probabilities': {self.label_encoder.inverse_transform([i])[0]: round(float(p), 3)
                              for i, p in enumerate(proba)},
            'actual_alignment': film.llm_closest_to,
        }

    def predict_rating(self, film):
        """Predict the LLM average rating."""
        pred = self.regressor.predict([self._extract_features(film)])[0]
        return {
            'predicted_llm_avg': round(pred, 2),
            'actual_llm_avg': film.llm_avg,
            'difference': round(abs(pred - film.llm_avg), 2),
        }

    def predict_from_features(self, runtime=120, year=2020, budget_tier='mid',
                               is_franchise=False, is_adaptation=False,
                               genres=None, imdb_rating=7.0, rt_critic=7.0, metacritic=6.5):
        """Predict from raw inputs (no Film object needed)."""
        genres = genres or []
        genre_vec = [1 if c.replace('genre_', '') in [g.lower().replace(' ', '_') for g in genres] else 0
                     for c in Film.GENRE_COLUMNS]

        features = [runtime, year, self.BUDGET_TIER_MAP.get(budget_tier, 0),
                    1 if is_franchise else 0, 1 if is_adaptation else 0,
                    10, 5000, 20.0, imdb_rating, rt_critic, metacritic] + genre_vec

        cls_pred = self.classifier.predict([features])[0]
        cls_proba = self.classifier.predict_proba([features])[0]

        return {
            'predicted_alignment': self.label_encoder.inverse_transform([cls_pred])[0],
            'predicted_rating': round(self.regressor.predict([features])[0], 2),
            'probabilities': {self.label_encoder.inverse_transform([i])[0]: round(float(p), 3)
                              for i, p in enumerate(cls_proba)},
        }


if __name__ == '__main__':
    fg = load_film_graph('data/processed/final_dataset.csv')

    analyzer = RatingAnalyzer(fg)
    print("Overall alignment:")
    for src, data in analyzer.overall_alignment().items():
        print(f"  {src}: {data['count']} ({data['pct']}%)")

    gvc = analyzer.gpt_vs_claude()
    print(f"\nGPT higher: {gvc['gpt_higher_pct']}%, Claude higher: {gvc['claude_higher_pct']}%")
    print(f"Avg GPT: {gvc['avg_gpt']}, Avg Claude: {gvc['avg_claude']}")

    predictor = RatingPredictor(fg)
    results = predictor.train()
    print(f"\nClassifier accuracy: {results['classifier_accuracy']}")
    print(f"Regressor MAE: {results['regressor_mae']}, R²: {results['regressor_r2']}")
    print(f"Top features: {list(results['top_features'].items())[:5]}")
