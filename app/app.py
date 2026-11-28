import os
import html
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="CineMatch", page_icon="🎬", layout="wide")
HERE = os.path.dirname(__file__)

# ---------- styling ----------
st.markdown("""
<style>
.hero {
    background: linear-gradient(135deg, #ff4b6e 0%, #7b2ff7 100%);
    border-radius: 18px; padding: 28px 32px; margin-bottom: 18px; color: white;
}
.hero h1 { margin: 0; font-size: 2.4rem; }
.hero p  { margin: 6px 0 0 0; opacity: .92; font-size: 1.05rem; }
.card {
    background: #1a1d29; border: 1px solid #2a2e3f; border-radius: 14px;
    overflow: hidden; height: 100%; margin-bottom: 14px;
    transition: transform .15s ease, border-color .15s ease;
}
.card:hover { transform: translateY(-4px); border-color: #ff4b6e; }
.card-top {
    height: 110px; display: flex; align-items: center; justify-content: center;
    font-size: 46px; background: linear-gradient(135deg, #2b2f45, #3b2a5a);
    position: relative;
}
.rank {
    position: absolute; top: 8px; left: 10px; background: #ff4b6e; color: white;
    border-radius: 999px; padding: 2px 10px; font-size: 13px; font-weight: 700;
}
.card-body { padding: 12px 14px 14px 14px; }
.title { font-weight: 700; font-size: 15px; line-height: 1.25; }
.year  { color: #9aa0b4; font-size: 13px; margin: 2px 0 8px 0; }
.chip {
    display: inline-block; background: #2a2e3f; color: #cfd3e6; border-radius: 999px;
    padding: 2px 9px; font-size: 11px; margin: 0 4px 4px 0;
}
</style>
""", unsafe_allow_html=True)

# ---------- data ----------
@st.cache_resource
def load():
    data = np.load(os.path.join(HERE, "model.npz"))
    movies = pd.read_csv(os.path.join(HERE, "movies.csv"))
    return data["components"], data["items"], data["pop"], movies

components, items, pop, movies = load()
m_idx = {int(m): i for i, m in enumerate(items)}
info = movies.set_index("movieId")

# dropdown sorted by popularity, so well-known movies come first
movies["pop"] = movies.movieId.map(lambda m: pop[m_idx[int(m)]])
movies = movies.sort_values("pop", ascending=False)
title_to_id = dict(zip(movies.title, movies.movieId))

GENRE_EMOJI = {
    "Animation": "🎨", "Children": "🧸", "Comedy": "😂", "Action": "💥",
    "Adventure": "🧭", "Sci-Fi": "🚀", "Horror": "👻", "Romance": "💕",
    "Crime": "🕵️", "Thriller": "😱", "Drama": "🎭", "Fantasy": "🧙",
    "War": "🎖️", "Western": "🤠", "Musical": "🎵", "Documentary": "🎥",
}

def emoji_for(genres):
    for g in genres.split("|"):
        if g in GENRE_EMOJI:
            return GENRE_EMOJI[g]
    return "🎬"

def recommend(liked_ids, k=10):
    v = np.zeros((1, len(items)))
    for m in liked_ids:
        v[0, m_idx[m]] = 1
    scores = ((v @ components.T) @ components).ravel()   # SVD projection
    for m in liked_ids:
        scores[m_idx[m]] = -np.inf                        # skip their own picks
    return [int(items[i]) for i in np.argsort(scores)[::-1][:k]]

def split_year(title):
    if title.endswith(")") and title[-6] == "(":
        return title[:-7], title[-5:-1]
    return title, ""

# ---------- header ----------
banner = os.path.join(HERE, "banner.jpg")
if os.path.exists(banner):
    st.image(banner, use_container_width=True)

st.markdown("""
<div class="hero">
  <h1>🎬 CineMatch</h1>
  <p>Pick movies you love and get personalized suggestions.
     Powered by SVD matrix factorization trained on MovieLens.</p>
</div>
""", unsafe_allow_html=True)

# ---------- input ----------
picks = st.multiselect(
    "🍿 Movies you like (pick 3 or more)",
    list(title_to_id),
    placeholder="Type to search, e.g. Toy Story, Matrix, Titanic...",
)
k = st.slider("Number of recommendations", 5, 20, 10)
go = st.button("✨ Recommend", type="primary")

# ---------- results ----------
if go:
    if len(picks) < 3:
        st.warning("Please pick at least 3 movies for better results.")
    else:
        ids = [title_to_id[t] for t in picks]
        recs = recommend(ids, k)
        st.subheader("Recommended for you")
        per_row = 5
        for start in range(0, len(recs), per_row):
            cols = st.columns(per_row)
            for col, (offset, mid) in zip(cols, enumerate(recs[start:start + per_row])):
                title, year = split_year(info.loc[mid, "title"])
                genres = info.loc[mid, "genres"]
                chips = "".join(f'<span class="chip">{html.escape(g)}</span>'
                                for g in genres.split("|")[:3])
                col.markdown(f"""
                <div class="card">
                  <div class="card-top"><span class="rank">#{start + offset + 1}</span>{emoji_for(genres)}</div>
                  <div class="card-body">
                    <div class="title">{html.escape(title)}</div>
                    <div class="year">{year}</div>
                    {chips}
                  </div>
                </div>""", unsafe_allow_html=True)

st.caption("Built by Saahil · SVD (20 factors) · Precision@10 = 0.090, NDCG@10 = 0.116 on a held-out test set")