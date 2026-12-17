from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Semantic Movie Finder", page_icon="🎬", layout="wide")

IMG_URL = "https://image.tmdb.org/t/p/w200"


@st.cache_data
def load_data():
    df = pd.read_csv("Data/movies.csv").reset_index(drop=True)

    for col in ["overview", "genres", "keywords", "tagline"]:
        df[col] = df[col].fillna("")

    yr = pd.to_datetime(df["release_date"], errors="coerce").dt.year.fillna(0).astype(int)
    df["year"] = yr
    df["label"] = df["title"] + " (" + yr.astype(str).replace("0", "N/A") + ")"
    emb = np.load("Data/embeddings.npy")
    return df, emb


@st.cache_resource
def load_model():
    # Match the model used when generating embeddings.npy
    return SentenceTransformer("all-MiniLM-L6-v2")


def init_state():
    if "liked" not in st.session_state:
        st.session_state.liked = set()
    if "disliked" not in st.session_state:
        st.session_state.disliked = set()
    if "watchlist" not in st.session_state:
        st.session_state.watchlist = set()
    if "movie_results" not in st.session_state:
        st.session_state.movie_results = None
    if "mood_results" not in st.session_state:
        st.session_state.mood_results = None


def toggle_like(idx):
    if idx in st.session_state.liked:
        st.session_state.liked.remove(idx)
    else:
        st.session_state.liked.add(idx)
        st.session_state.disliked.discard(idx)


def toggle_dislike(idx):
    if idx in st.session_state.disliked:
        st.session_state.disliked.remove(idx)
    else:
        st.session_state.disliked.add(idx)
        st.session_state.liked.discard(idx)


def toggle_watchlist(idx):
    if idx in st.session_state.watchlist:
        st.session_state.watchlist.remove(idx)
    else:
        st.session_state.watchlist.add(idx)


def apply_filters(scores, lang, min_rating, exclude_idx=None):
    mask = df["vote_average"] >= min_rating
    if lang == "Hindi":
        mask = mask & (df["original_language"] == "hi")
    elif lang == "English":
        mask = mask & (df["original_language"] == "en")

    if exclude_idx is not None:
        mask.iloc[exclude_idx] = False

    for bad_idx in st.session_state.disliked:
        mask.iloc[bad_idx] = False

    return pd.Series(scores, index=df.index)[mask]


def render_movie_card(m, idx, val, key_prefix):
    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 5, 1])

        p = m.get("poster_path", "")
        if pd.notna(p) and str(p).strip() != "":
            c1.image(IMG_URL + str(p))

        yr_display = m["year"] if m["year"] else "N/A"
        lang_name = "Hindi" if m["original_language"] == "hi" else "English"

        c2.markdown(f"### 🎥 {m['title']} ({yr_display})")
        c2.caption(f"{lang_name} • {m['genres']} • ⭐ {m['vote_average']:.1f}")
        c2.write(m["overview"])

        b1, b2, b3, _ = c2.columns([1.2, 1.3, 1.5, 2.5])
        is_liked = idx in st.session_state.liked
        is_disliked = idx in st.session_state.disliked
        is_saved = idx in st.session_state.watchlist

        b1.button(
            "👍 Liked" if is_liked else "👍 Like",
            key=f"{key_prefix}_like_{idx}",
            on_click=toggle_like,
            args=(idx,),
        )
        b2.button(
            "👎 Disliked" if is_disliked else "👎 Dislike",
            key=f"{key_prefix}_dislike_{idx}",
            on_click=toggle_dislike,
            args=(idx,),
        )
        b3.button(
            "✓ Saved" if is_saved else "+ Watchlist",
            key=f"{key_prefix}_wl_{idx}",
            on_click=toggle_watchlist,
            args=(idx,),
        )

        match_pct = max(0, min(100, round(float(val) * 100)))
        c3.metric("Match Score", f"{match_pct}%")


def top_genres_from_indices(indices, limit=5):
    counts = Counter()
    for idx in indices:
        raw_genres = str(df.loc[idx, "genres"])
        for g in raw_genres.split(","):
            genre = g.strip()
            if genre:
                counts[genre] += 1
    return counts.most_common(limit)


init_state()
df, emb = load_data()

st.title("🎬 Semantic Movie Finder (Hindi & English)")
st.caption("Find similar movies using embeddings across plot, genres, tagline, and keywords.")

with st.sidebar:
    st.subheader("Filters")
    lang = st.radio("Language", ["All", "Hindi", "English"])
    top_k = st.slider("Number of recommendations", 3, 10, 5)
    min_rating = st.slider("Minimum rating", 0.0, 9.0, 0.0, 0.5)

    st.divider()
    st.subheader("Session Activity")
    st.write(f"Liked: **{len(st.session_state.liked)}**")
    st.write(f"Disliked: **{len(st.session_state.disliked)}**")
    st.write(f"Watchlist: **{len(st.session_state.watchlist)}**")

tab1, tab2, tab3 = st.tabs(["Search by Movie", "Search by Mood", "Session Insights"])

with tab1:
    movie_choice = st.selectbox("Select a movie", df["label"].values)

    if st.button("Recommend", type="primary"):
        idx = int(df.index[df["label"] == movie_choice][0])
        # Normalized embeddings let us use dot product for cosine similarity
        scores = emb @ emb[idx]
        st.session_state.movie_results = {
            "source_idx": idx,
            "scores": scores,
        }

    if st.session_state.movie_results is not None:
        src_idx = st.session_state.movie_results["source_idx"]
        filtered = apply_filters(
            st.session_state.movie_results["scores"],
            lang,
            min_rating,
            exclude_idx=src_idx,
        )
        top_movies = filtered.nlargest(top_k)

        st.subheader(f"Movies similar to {df.loc[src_idx, 'title']}:")
        if top_movies.empty:
            st.info("No matching movies found with the current filters.")
        else:
            for i, val in top_movies.items():
                render_movie_card(df.loc[i], int(i), val, "movie")

with tab2:
    mood = st.text_input(
        "Describe your mood or story idea",
        placeholder="e.g. dark sci-fi thriller with a plot twist, or feel-good road trip comedy",
    )

    if st.button("Search Mood", type="primary"):
        if mood.strip() == "":
            st.warning("Please enter a mood or story idea to search")
        else:
            model = load_model()
            q_vec = model.encode([mood.strip()], normalize_embeddings=True)[0]
            scores = emb @ q_vec
            st.session_state.mood_results = {
                "query": mood.strip(),
                "scores": scores,
            }

    if st.session_state.mood_results is not None:
        filtered = apply_filters(
            st.session_state.mood_results["scores"],
            lang,
            min_rating,
        )
        top_movies = filtered.nlargest(top_k)

        st.subheader("Top matches for your mood:")
        if top_movies.empty:
            st.info("No matching movies found with the current filters.")
        else:
            for i, val in top_movies.items():
                render_movie_card(df.loc[i], int(i), val, "mood")

with tab3:
    st.subheader("Session Insights")

    m1, m2, m3 = st.columns(3)
    m1.metric("Liked", len(st.session_state.liked))
    m2.metric("Disliked", len(st.session_state.disliked))
    m3.metric("Watchlist", len(st.session_state.watchlist))

    picked_indices = sorted(st.session_state.liked | st.session_state.watchlist)
    if picked_indices:
        avg_rating = df.loc[picked_indices, "vote_average"].mean()
        st.metric("Average Rating of Liked & Saved Picks", f"{avg_rating:.2f}")

        genre_counts = top_genres_from_indices(picked_indices, limit=5)
        if genre_counts:
            st.markdown("#### Top Genres in Your Picks")
            chart_df = pd.DataFrame(genre_counts, columns=["Genre", "Count"])
            if len({c for _, c in genre_counts}) == 1:
                st.caption("Each top genre currently appears once in your liked or saved movies.")
            st.bar_chart(chart_df, x="Genre", y="Count", sort=False)
    else:
        st.info("Like movies or add them to your watchlist to see genre and rating insights.")

    st.divider()
    st.subheader("Saved Watchlist")

    if not st.session_state.watchlist:
        st.write("No movies saved in your watchlist yet.")
    else:
        for w_idx in sorted(st.session_state.watchlist):
            m = df.loc[w_idx]
            with st.container(border=True):
                c1, c2 = st.columns([6, 1])
                yr_display = m["year"] if m["year"] else "N/A"
                c1.write(f"**{m['title']} ({yr_display})** — {m['genres']} • ⭐ {m['vote_average']:.1f}")
                c2.button("Remove", key=f"wl_remove_{w_idx}", on_click=toggle_watchlist, args=(w_idx,))