import streamlit as st
import pandas as pd
import numpy as np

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


df, emb = load_data()

st.title("🎬 Semantic Movie Finder (Hindi & English)")
st.caption("Find similar movies using embeddings across plot, genres, tagline, and keywords.")

with st.sidebar:
    st.subheader("Filters")
    lang = st.radio("Language", ["All", "Hindi", "English"])
    top_k = st.slider("Number of recommendations", 3, 10, 5)
    min_rating = st.slider("Minimum rating", 0.0, 9.0, 0.0, 0.5)

movie_choice = st.selectbox("Select a movie", df["label"].values)

if st.button("Recommend", type="primary"):
    idx = int(df.index[df["label"] == movie_choice][0])

    # embeddings already normalized hain so dot product works directly
    scores = emb @ emb[idx]
    sim_scores = pd.Series(scores, index=df.index)

    mask = df["vote_average"] >= min_rating
    if lang == "Hindi":
        mask = mask & (df["original_language"] == "hi")
    elif lang == "English":
        mask = mask & (df["original_language"] == "en")
    mask.iloc[idx] = False

    top_movies = sim_scores[mask].nlargest(top_k)

    st.subheader(f"Movies similar to {df.loc[idx, 'title']}:")
    for i, val in top_movies.items():
        m = df.loc[i]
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

            match_pct = max(0, min(100, round(float(val) * 100)))
            c3.metric("Similarity", f"{match_pct}%")