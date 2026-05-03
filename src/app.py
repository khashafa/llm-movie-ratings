"""
app.py

Streamlit interface with four interaction modes:
1. Film Lookup — search and compare ratings
2. Graph Explorer — network stats, paths, subgraphs
3. Pattern Finder — alignment breakdowns by feature
4. Rating Predictor — predict LLM behavior from inputs
"""

import streamlit as st
import pandas as pd
import networkx as nx
from collections import defaultdict

from film import Film, FilmGraph, load_film_graph, compute_similarity
from analysis import RatingAnalyzer, RatingPredictor


st.set_page_config(page_title="LLM Movie Ratings", page_icon="🎬", layout="wide")


@st.cache_resource
def get_film_graph():
    return load_film_graph('data/processed/final_dataset.csv', threshold=0.35)

@st.cache_resource
def get_analyzer(_fg):
    return RatingAnalyzer(_fg)

@st.cache_resource
def get_predictor(_fg):
    pred = RatingPredictor(_fg)
    pred.train()
    return pred


# sidebar
st.sidebar.title("🎬 LLM Movie Ratings")
st.sidebar.markdown("How do AI models rate movies compared to critics and audiences?")

mode = st.sidebar.radio("Choose a mode:", [
    "🔍 Film Lookup", "🕸️ Graph Explorer", "📊 Pattern Finder", "🔮 Rating Predictor"
])

fg = get_film_graph()
analyzer = get_analyzer(fg)
predictor = get_predictor(fg)

stats = fg.graph_stats()
st.sidebar.markdown("---")
st.sidebar.metric("Films", stats['nodes'])
st.sidebar.metric("Graph Edges", f"{stats['edges']:,}")
st.sidebar.metric("Avg Connections", stats['avg_degree'])


# ── mode 1: film lookup ──

def film_lookup():
    st.header("🔍 Film Lookup")
    all_titles = sorted([f.title for f in fg.films])
    search = st.selectbox("Search for a film:", [""] + all_titles,
                          format_func=lambda x: x if x else "Type to search...")
    if not search:
        return

    film = fg.get_film(search)
    if not film:
        st.warning("Film not found.")
        return

    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader(f"{film.title} ({film.year})")
        st.markdown(f"**Director:** {', '.join(film.directors)}")
        st.markdown(f"**Genre:** {', '.join(film.genres)}")
        st.markdown(f"**Runtime:** {film.runtime} min")
        st.markdown(f"**Budget Tier:** {film.budget_tier}")
        if film.is_franchise:
            st.markdown(f"**Franchise:** {film.franchise_name}")
        if film.is_adaptation:
            st.markdown(f"**Adaptation:** {film.adaptation_type}")

    with col2:
        st.subheader("Rating Comparison")
        ratings_data = {
            'Source': ['IMDB', 'RT Critic', 'Metacritic', 'GPT', 'Claude', 'LLM Avg'],
            'Rating': [film.imdb_rating, film.rt_critic, film.metacritic,
                       film.llm_gpt, film.llm_claude, film.llm_avg]
        }
        df_ratings = pd.DataFrame(ratings_data).dropna()
        st.bar_chart(df_ratings.set_index('Source'), height=300)
        st.markdown(f"**LLM most aligned with:** `{film.llm_closest_to.upper()}`")
        st.markdown(f"**LLM vs IMDB:** {film.llm_vs_imdb:+.1f} | "
                    f"**vs RT:** {film.llm_vs_rt_critic:+.1f} | "
                    f"**vs MC:** {film.llm_vs_metacritic:+.1f}")

    # similar films
    st.subheader("Most Similar Films")
    neighbors = fg.neighbors(film.tmdb_id, 10)
    if neighbors:
        st.dataframe(pd.DataFrame([
            {'Title': f"{n.title} ({n.year})", 'Similarity': f"{s:.3f}",
             'LLM Avg': n.llm_avg, 'IMDB': n.imdb_rating, 'Aligned With': n.llm_closest_to}
            for n, s in neighbors
        ]), use_container_width=True, hide_index=True)

    # prediction
    st.subheader("Model Prediction")
    pa = predictor.predict_alignment(film)
    pr = predictor.predict_rating(film)
    pc1, pc2 = st.columns(2)
    pc1.metric("Predicted Alignment", pa['predicted_alignment'].upper(),
               delta=f"Actual: {pa['actual_alignment'].upper()}")
    pc2.metric("Predicted LLM Rating", pr['predicted_llm_avg'],
               delta=f"Actual: {pr['actual_llm_avg']}")


# ── mode 2: graph explorer ──

def graph_explorer():
    st.header("🕸️ Graph Explorer")
    tab1, tab2, tab3 = st.tabs(["Graph Stats", "Path Finder", "Subgraph Analysis"])

    with tab1:
        c1, c2, c3 = st.columns(3)
        c1.metric("Nodes", stats['nodes'])
        c2.metric("Edges", f"{stats['edges']:,}")
        c3.metric("Density", stats['density'])
        c4, c5, c6 = st.columns(3)
        c4.metric("Components", stats['components'])
        c5.metric("Avg Degree", stats['avg_degree'])
        c6.metric("Clustering", stats['avg_clustering'])

        st.subheader("Most Connected Films")
        degrees = sorted(fg.graph.degree(), key=lambda x: x[1], reverse=True)[:20]
        st.dataframe(pd.DataFrame([
            {'Title': f"{fg.film_index[nid].title} ({fg.film_index[nid].year})",
             'Connections': deg, 'LLM Avg': fg.film_index[nid].llm_avg,
             'IMDB': fg.film_index[nid].imdb_rating,
             'Genres': ', '.join(fg.film_index[nid].genres[:3])}
            for nid, deg in degrees
        ]), use_container_width=True, hide_index=True)

    with tab2:
        st.subheader("Find Path Between Two Films")
        all_titles = sorted([f.title for f in fg.films])
        c1, c2 = st.columns(2)
        film_a = c1.selectbox("From:", [""] + all_titles, key="path_from")
        film_b = c2.selectbox("To:", [""] + all_titles, key="path_to")

        if film_a and film_b and film_a != film_b:
            fa, fb = fg.get_film(film_a), fg.get_film(film_b)
            if fa and fb:
                path = fg.shortest_path(fa.tmdb_id, fb.tmdb_id)
                if path:
                    st.success(f"Path: {len(path)} films, {len(path)-1} hops")
                    st.dataframe(pd.DataFrame([
                        {'Step': i, 'Title': f"{f.title} ({f.year})",
                         'LLM Avg': f.llm_avg, 'IMDB': f.imdb_rating,
                         'Genres': ', '.join(f.genres[:3])}
                        for i, f in enumerate(path)
                    ]), use_container_width=True, hide_index=True)
                    st.info(f"Direct similarity: {compute_similarity(fa, fb):.3f}")
                else:
                    st.warning("No path found.")

    with tab3:
        st.subheader("Subgraph by Attribute")
        attr = st.selectbox("Group by:", ['budget_tier', 'decade', 'llm_closest_to', 'is_franchise'])
        values = sorted(set(str(getattr(f, attr)) for f in fg.films))
        selected = st.selectbox("Value:", values)

        if attr == 'decade': typed_val = int(selected)
        elif attr == 'is_franchise': typed_val = selected == 'True'
        else: typed_val = selected

        sub = fg.subgraph_by_attribute(attr, typed_val)
        matching = fg.films_by_attribute(attr, typed_val)
        c1, c2, c3 = st.columns(3)
        c1.metric("Films", sub.number_of_nodes())
        c2.metric("Internal Edges", sub.number_of_edges())
        if sub.number_of_nodes() > 1:
            c3.metric("Density", round(nx.density(sub), 4))
        if matching:
            m1, m2 = st.columns(2)
            m1.metric("Avg LLM", round(sum(f.llm_avg for f in matching) / len(matching), 2))
            m2.metric("Avg IMDB", round(sum(f.imdb_rating for f in matching) / len(matching), 2))


# ── mode 3: pattern finder ──

def pattern_finder():
    st.header("📊 Pattern Finder")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["Overview", "By Genre", "By Budget", "By Decade", "Divergences"])

    with tab1:
        alignment = analyzer.overall_alignment()
        cols = st.columns(3)
        for col, (src, data) in zip(cols, alignment.items()):
            col.metric(src.upper(), f"{data['pct']}%", delta=f"{data['count']} films")

        st.subheader("GPT vs Claude")
        gvc = analyzer.gpt_vs_claude()
        c1, c2, c3 = st.columns(3)
        c1.metric("GPT Higher", f"{gvc['gpt_higher_pct']}%")
        c2.metric("Claude Higher", f"{gvc['claude_higher_pct']}%")
        c3.metric("Same", f"{gvc['same_pct']}%")

        st.subheader("Franchise vs Original")
        fr = analyzer.franchise_analysis()
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Franchise**")
            st.write(fr['franchise'])
        with c2:
            st.markdown("**Non-Franchise**")
            st.write(fr['non_franchise'])

    with tab2:
        by_genre = analyzer.alignment_by_genre()
        rows = []
        for genre, data in by_genre.items():
            row = {'Genre': genre, 'Films': data['count'], 'Avg LLM': data['avg_llm'],
                   'Avg IMDB': data['avg_imdb'], 'Avg RT': data['avg_rt']}
            row.update({f"% {k}": v for k, v in data['pct'].items()})
            rows.append(row)
        st.dataframe(pd.DataFrame(rows).sort_values('Films', ascending=False),
                     use_container_width=True, hide_index=True)

    with tab3:
        by_budget = analyzer.avg_ratings_by('budget_tier')
        st.dataframe(pd.DataFrame([
            {'Tier': t, 'Films': d['count'], 'Avg IMDB': d['avg_imdb'],
             'Avg RT': d['avg_rt'], 'Avg MC': d['avg_metacritic'],
             'Avg LLM': d['avg_llm'], 'Avg GPT': d['avg_gpt'], 'Avg Claude': d['avg_claude']}
            for t, d in by_budget.items()
        ]), use_container_width=True, hide_index=True)

    with tab4:
        by_decade = analyzer.avg_ratings_by('decade')
        df_dec = pd.DataFrame([
            {'Decade': f"{d}s", 'Films': data['count'], 'Avg IMDB': data['avg_imdb'],
             'Avg LLM': data['avg_llm'],
             'Gap': round(data['avg_llm'] - data['avg_imdb'], 2)}
            for d, data in by_decade.items()
        ])
        st.dataframe(df_dec, use_container_width=True, hide_index=True)
        st.line_chart(df_dec[['Decade', 'Avg IMDB', 'Avg LLM']].set_index('Decade'))

    with tab5:
        source = st.selectbox("Compare LLM to:", ['imdb', 'rt_critic', 'metacritic'])
        divs = analyzer.biggest_divergences(source, 20)
        st.dataframe(pd.DataFrame([
            {'Title': f"{f.title} ({f.year})", 'LLM Avg': llm,
             source.upper(): human, 'Diff': f"{diff:+.1f}",
             'Direction': 'LLM Higher' if diff > 0 else 'LLM Lower'}
            for f, llm, human, diff in divs
        ]), use_container_width=True, hide_index=True)


# ── mode 4: predictor ──

def rating_predictor():
    st.header("🔮 Rating Predictor")
    tab1, tab2 = st.tabs(["Predict", "Model Info"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            runtime = st.slider("Runtime (min)", 60, 240, 120)
            year = st.slider("Year", 1970, 2025, 2020)
            budget_tier = st.selectbox("Budget Tier", ['low', 'mid', 'high', 'blockbuster'])
            is_franchise = st.checkbox("Franchise")
            is_adaptation = st.checkbox("Adaptation")
        with c2:
            imdb = st.slider("IMDB Rating", 1.0, 10.0, 7.0, 0.1)
            rt = st.slider("RT Critic (0-10)", 0.0, 10.0, 7.0, 0.1)
            mc = st.slider("Metacritic (0-10)", 0.0, 10.0, 6.5, 0.1)
            genres = st.multiselect("Genres", [
                'action', 'adventure', 'animation', 'comedy', 'crime', 'drama',
                'family', 'fantasy', 'horror', 'mystery', 'romance',
                'science_fiction', 'thriller', 'war'
            ], default=['action'])

        if st.button("Predict", type="primary"):
            result = predictor.predict_from_features(
                runtime=runtime, year=year, budget_tier=budget_tier,
                is_franchise=is_franchise, is_adaptation=is_adaptation,
                genres=genres, imdb_rating=imdb, rt_critic=rt, metacritic=mc)

            r1, r2 = st.columns(2)
            with r1:
                st.metric("Predicted Alignment", result['predicted_alignment'].upper())
                for src, prob in sorted(result['probabilities'].items(), key=lambda x: -x[1]):
                    st.progress(prob, text=f"{src}: {prob:.1%}")
            with r2:
                st.metric("Predicted LLM Rating", f"{result['predicted_rating']:.1f} / 10")

    with tab2:
        c1, c2, c3 = st.columns(3)
        c1.metric("Classifier Accuracy", f"{predictor.classifier_accuracy:.1%}")
        c2.metric("Regressor MAE", f"{predictor.regressor_mae:.2f}")
        c3.metric("Regressor R²", f"{predictor.regressor_r2:.3f}")

        st.subheader("Feature Importances")
        imp = pd.DataFrame([{'Feature': f, 'Importance': i}
                            for f, i in list(predictor.feature_importances.items())[:15]])
        st.bar_chart(imp.set_index('Feature'), height=400)


# route
if mode == "🔍 Film Lookup": film_lookup()
elif mode == "🕸️ Graph Explorer": graph_explorer()
elif mode == "📊 Pattern Finder": pattern_finder()
elif mode == "🔮 Rating Predictor": rating_predictor()
