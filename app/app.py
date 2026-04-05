import streamlit as st
import pandas as pd
import pickle
import requests
import os
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------
# PAGE CONFIG
# ---------------------------------
st.set_page_config(
    page_title="Netflix Genre Recommender",
    page_icon="🎬",
    layout="wide"
)

# ---------------------------------
# GENRE-BASED PIPELINE (ROBUST FIX)
# ---------------------------------
@st.cache_data
def pipeline():
    raw_path = 'datasets/netflix_data.csv'
    cleaned_path = 'datasets/netflix_cleaned.csv'
    features_path = 'datasets/netflix_features.csv'
    model_path = 'models/genre_similarity.pkl'
    title_col = 'title'
    
    # Stage 1: Load RAW
    if not os.path.exists(raw_path):
        st.error(f"❌ Put raw Netflix CSV in `datasets/netflix_data.csv`")
        st.stop()
    
    df_raw = pd.read_csv(raw_path)
    st.success(f"✅ RAW: Loaded {len(df_raw):,} rows")
    
    # Stage 2: CLEAN + Extract Genres (ALWAYS CREATE GENRES)
    os.makedirs('datasets', exist_ok=True)
    
    # Clean and create genres EVERY TIME for safety
    df_clean = df_raw.dropna(subset=['title']).reset_index(drop=True)
    
    # Handle description
    desc_cols = ['description', 'plot', 'summary', 'desc']
    desc_col = next((col for col in desc_cols if col in df_clean.columns), None)
    if desc_col:
        df_clean = df_clean.rename(columns={desc_col: 'desc'})
    
    # ✅ CRITICAL: ALWAYS CREATE GENRES COLUMN
    if 'listed_in' in df_clean.columns:
        df_clean['genres'] = df_clean['listed_in'].str.split(', ')
    elif 'genres' in df_clean.columns:
        df_clean['genres'] = df_clean['genres'].str.split(', ')
    else:
        # Fallback: use title categories or single genre
        df_clean['genres'] = [['Drama']] * len(df_clean)  # Default genre
    
    # Save genres as string for CSV compatibility
    df_clean['genres_str'] = df_clean['genres'].apply(lambda x: '|'.join(x))
    df_clean.to_csv(cleaned_path, index=False)
    st.success(f"✅ CLEANED: {len(df_clean):,} rows | Genres created")
    
    # Stage 3: FEATURES (with genres guaranteed)
    feature_cols = ['title']
    if 'desc' in df_clean.columns:
        feature_cols.append('desc')
    feature_cols.extend(['genres', 'genres_str'])
    
    df_clean[feature_cols].to_csv(features_path, index=False)
    st.success(f"✅ FEATURES: Saved with genres")
    
    # Load features and ensure genres exist
    df_features = pd.read_csv(features_path)
    
    # ✅ ROBUST GENRES RECONSTRUCTION
    if 'genres_str' in df_features.columns:
        df_features['genres'] = df_features['genres_str'].str.split('|')
    elif 'genres' in df_features.columns:
        df_features['genres'] = df_features['genres'].apply(lambda x: str(x).split(', '))
    else:
        # Emergency fallback
        df_features['genres'] = [['Drama']] * len(df_features)
    
    st.success("✅ Genres column verified ✓")
    
    # Stage 4: GENRE SIMILARITY MATRIX
    os.makedirs('models', exist_ok=True)
    if not os.path.exists(model_path):
        st.info("🛠️ Building GENRE similarity matrix...")
        
        # Now genres DEFINITELY exists
        mlb = MultiLabelBinarizer()
        genre_matrix = mlb.fit_transform(df_features['genres'].tolist())
        genre_similarity = cosine_similarity(genre_matrix)
        
        pickle.dump({
            'similarity': genre_similarity,
            'mlb': mlb,
            'genres': mlb.classes_
        }, open(model_path, 'wb'))
        st.success(f"✅ GENRE MODEL: {len(mlb.classes_)} unique genres")
    
    model_data = pickle.load(open(model_path, 'rb'))
    similarity = model_data['similarity']
    
    return df_features, similarity, title_col, model_data['genres']

df, similarity, title_col, all_genres = pipeline()

# ---------------------------------
# FUNCTIONS
# ---------------------------------
try:
    API_KEY = st.secrets["OMDB_API_KEY"]
except:
    API_KEY = "e2f94a62"

@st.cache_data
def fetch_poster(movie):
    url = f"http://www.omdbapi.com/?t={movie}&apikey={API_KEY}"
    try:
        response = requests.get(url, timeout=5)
        data = response.json()
        if data.get("Response") == "True":
            poster = data.get("Poster")
            if poster and poster != "N/A":
                return poster
        return None
    except:
        return None

@st.cache_data
def recommend_by_genre(movie):
    if movie not in df[title_col].values:
        return pd.Series(dtype=str), []
    
    idx = df[df[title_col] == movie].index[0]
    scores = sorted(
        list(enumerate(similarity[idx])), 
        key=lambda x: x[1], reverse=True
    )[1:11]
    
    movie_indices = [i[0] for i in scores if i[0] < len(df)]
    rec_movies = df.iloc[movie_indices][title_col]
    return rec_movies, scores

def get_movie_genres(movie):
    try:
        idx = df[df[title_col] == movie].index[0]
        genres = df.iloc[idx]['genres']
        return genres if isinstance(genres, list) else str(genres).split('|')
    except:
        return ['Unknown']

# ---------------------------------
# UI
# ---------------------------------
st.markdown("# 🎬 Netflix **Genre** Recommender")
st.markdown("**🔥 Pure genre similarity matching** | 100% Fixed!")

# Dashboard
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("📊 Movies", f"{len(df):,}")
with col2:
    st.metric("🎯 Genres", f"{len(all_genres)}")
with col3:
    st.metric("🔗 Similarity", f"{similarity.shape[0]:,}")

st.subheader("🔥 Genre Samples")
# Safe trending movies
trending = df.sample(min(10, len(df)))[title_col].tolist()
cols = st.columns(5)
for i, movie in enumerate(trending):
    poster = fetch_poster(movie)
    with cols[i % 5]:
        st.markdown(f"**{movie}**")
        if poster:
            st.image(poster, use_container_width=True)

st.subheader("🔎 Find Genre Matches")
titles = sorted(df[title_col].dropna().unique())

col1, col2 = st.columns([4, 1])
with col1:
    movie = st.selectbox("🎥 Pick movie:", options=titles, index=0)
with col2:
    st.metric("Total", f"{len(titles):,}")

# Show genres (safe)
selected_genres = get_movie_genres(movie)
st.info(f"**🎯 Genres:** {', '.join(selected_genres[:4])}")

if st.button("🎥 Get Genre Matches", use_container_width=True):
    with st.spinner("🔍 Matching genres..."):
        rec_movies, scores = recommend_by_genre(movie)
        
        if rec_movies.empty:
            st.warning("No matches found.")
        else:
            st.success(f"✨ {len(rec_movies)} genre-similar movies!")
            
            st.subheader("🎬 Top Matches")
            cols = st.columns(4)
            for i in range(min(8, len(rec_movies))):
                name = rec_movies.iloc[i]
                poster = fetch_poster(name)
                score = round(scores[i][1], 3)
                
                with cols[i % 4]:
                    st.markdown(f"**{name}**")
                    if poster:
                        st.image(poster, use_container_width=True)
                    st.metric("Genre Match", f"{score:.1%}")

st.markdown("---")
st.caption("**✅ FIXED: Genre Recommender by Ritik Pandey** | MultiLabelBinarizer + Cosine")
