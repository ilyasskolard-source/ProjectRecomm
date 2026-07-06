# ==========================================================
# YaneCode Academy - Formation d'été 2026
# Projet : Projet de Recommandation des Films
# Prof   : TAOUSSI Jamal
# Version: Application Streamlit simple et designée
# ==========================================================

import ast
import difflib
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ----------------------------------------------------------
# Configuration générale de la page
# ----------------------------------------------------------
st.set_page_config(
    page_title="YaneCode Movies Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ----------------------------------------------------------
# Style CSS personnalisé
# ----------------------------------------------------------
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(135deg, #08111f 0%, #0b1730 45%, #101828 100%);
            color: #ffffff;
        }

        .main-title {
            font-size: 46px;
            font-weight: 900;
            text-align: center;
            color: #ffffff;
            margin-bottom: 5px;
        }

        .subtitle {
            text-align: center;
            font-size: 18px;
            color: #b8c7e0;
            margin-bottom: 25px;
        }

        .project-card {
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.14);
            border-radius: 22px;
            padding: 22px;
            box-shadow: 0px 15px 45px rgba(0, 0, 0, 0.25);
            margin-bottom: 20px;
        }

        .movie-card {
            background: rgba(255, 255, 255, 0.09);
            border: 1px solid rgba(255, 255, 255, 0.13);
            border-radius: 22px;
            padding: 18px 22px;
            margin-bottom: 18px;
            box-shadow: 0px 12px 30px rgba(0, 0, 0, 0.22);
        }

        .movie-title {
            font-size: 24px;
            font-weight: 800;
            color: #ffffff;
            margin-bottom: 8px;
        }

        .movie-meta {
            color: #9fb3d9;
            font-size: 14px;
            margin-bottom: 10px;
        }

        .movie-overview {
            color: #dce6f8;
            font-size: 15px;
            line-height: 1.55;
        }

        .score-badge {
            display: inline-block;
            background: linear-gradient(135deg, #38bdf8, #2563eb);
            color: white;
            padding: 6px 12px;
            border-radius: 999px;
            font-size: 13px;
            font-weight: 700;
            margin-top: 6px;
        }

        .small-note {
            color: #b8c7e0;
            font-size: 14px;
        }

        div[data-testid="stTextInput"] input {
            border-radius: 14px;
            border: 1px solid rgba(56, 189, 248, 0.55);
            background-color: rgba(255, 255, 255, 0.96);
            color: #111827;
        }

        div.stButton > button {
            border-radius: 14px;
            background: linear-gradient(135deg, #38bdf8, #2563eb);
            color: white;
            font-weight: 800;
            border: none;
            padding: 0.7rem 1.4rem;
        }

        section[data-testid="stSidebar"] {
            background: #07101f;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ----------------------------------------------------------
# Fonctions utilitaires
# ----------------------------------------------------------
DATA_PATH = Path(__file__).parent / "movies_metadata.csv"
TMDB_POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"
PLACEHOLDER_POSTER = "https://placehold.co/500x750/0f172a/ffffff?text=No+Poster"


def extract_genres(genres_text):
    """Convertit la colonne genres en une chaîne simple.

    Dans le dataset TMDB, la colonne genres est souvent stockée sous forme
    de liste de dictionnaires, par exemple :
    [{'id': 16, 'name': 'Animation'}, {'id': 35, 'name': 'Comedy'}]
    """
    try:
        genres = ast.literal_eval(genres_text)
        if isinstance(genres, list):
            return " ".join([g.get("name", "") for g in genres if isinstance(g, dict)])
    except Exception:
        return ""
    return ""


def build_poster_url(poster_path):
    """Retourne l'URL complète de l'affiche du film."""
    if pd.isna(poster_path) or str(poster_path).strip() == "":
        return PLACEHOLDER_POSTER
    poster_path = str(poster_path).strip()
    if poster_path.startswith("http"):
        return poster_path
    if not poster_path.startswith("/"):
        poster_path = "/" + poster_path
    return TMDB_POSTER_BASE_URL + poster_path


@st.cache_data(show_spinner="Chargement et nettoyage du dataset...")
def load_data():
    """Charge et prépare le dataset des films."""
    df = pd.read_csv(DATA_PATH, low_memory=False)

    # Colonnes utiles pour le projet
    useful_columns = [
        "title",
        "overview",
        "genres",
        "poster_path",
        "release_date",
        "vote_average",
        "vote_count",
        "popularity",
    ]
    df = df[useful_columns].copy()

    # Nettoyage de base
    df = df.dropna(subset=["title", "overview"]).copy()
    df["title"] = df["title"].astype(str).str.strip()
    df["overview"] = df["overview"].astype(str).str.strip()
    df = df[df["title"] != ""]
    df = df[df["overview"] != ""]
    df = df.drop_duplicates(subset=["title"]).reset_index(drop=True)

    # Transformation des genres et création du texte de recommandation
    df["genres_text"] = df["genres"].fillna("[]").apply(extract_genres)
    df["content"] = df["overview"] + " " + df["genres_text"]

    # Métadonnées affichables
    df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    df["poster_url"] = df["poster_path"].apply(build_poster_url)
    df["vote_average"] = pd.to_numeric(df["vote_average"], errors="coerce").fillna(0)
    df["vote_count"] = pd.to_numeric(df["vote_count"], errors="coerce").fillna(0).astype(int)
    df["popularity"] = pd.to_numeric(df["popularity"], errors="coerce").fillna(0)

    return df


@st.cache_resource(show_spinner="Construction du modèle de recommandation...")
def build_model(content_series):
    """Crée la matrice TF-IDF utilisée pour comparer les films."""
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=7000,
        ngram_range=(1, 2),
        min_df=2,
    )
    matrix = vectorizer.fit_transform(content_series)
    return vectorizer, matrix


def find_movie_index(user_title, titles):
    """Trouve le film le plus proche du titre saisi par l'utilisateur."""
    normalized_titles = {title.lower(): i for i, title in enumerate(titles)}
    cleaned_title = user_title.strip().lower()

    # Cas 1 : correspondance exacte
    if cleaned_title in normalized_titles:
        return normalized_titles[cleaned_title], titles[normalized_titles[cleaned_title]], True

    # Cas 2 : recherche approximative
    matches = difflib.get_close_matches(user_title, titles, n=1, cutoff=0.35)
    if matches:
        matched_title = matches[0]
        return titles.index(matched_title), matched_title, False

    return None, None, False


def recommend_movies(movie_index, df, tfidf_matrix, top_n=5):
    """Retourne les films les plus similaires au film choisi."""
    selected_vector = tfidf_matrix[movie_index]
    similarity_scores = cosine_similarity(selected_vector, tfidf_matrix).flatten()

    # Tri décroissant selon la similarité, en excluant le film lui-même
    similar_indices = similarity_scores.argsort()[::-1]
    similar_indices = [idx for idx in similar_indices if idx != movie_index]
    top_indices = similar_indices[:top_n]

    results = df.iloc[top_indices].copy()
    results["similarity"] = similarity_scores[top_indices]
    return results


def display_movie_card(movie, rank):
    """Affiche une carte designée pour un film recommandé."""
    left, right = st.columns([4, 1.25], gap="large")

    with left:
        year = "" if pd.isna(movie.get("year")) else int(movie.get("year"))
        genres = movie.get("genres_text", "") or "Genre non disponible"
        vote = float(movie.get("vote_average", 0))
        vote_count = int(movie.get("vote_count", 0))
        similarity = float(movie.get("similarity", 0)) * 100

        st.markdown(
            f"""
            <div class="movie-card">
                <div class="movie-title">#{rank} — {movie['title']}</div>
                <div class="movie-meta">📅 {year} &nbsp; | &nbsp; 🎭 {genres} &nbsp; | &nbsp; ⭐ {vote:.1f}/10 ({vote_count} votes)</div>
                <div class="movie-overview">{movie['overview']}</div>
                <div class="score-badge">Similarité : {similarity:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.image(movie["poster_url"], use_container_width=True)


# ----------------------------------------------------------
# Interface principale
# ----------------------------------------------------------
st.markdown('<div class="main-title">🎬 Movie Recommender System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">YaneCode Academy — Formation d’été 2026 | Projet : Recommandation des Films | Prof : TAOUSSI Jamal</div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.image("https://placehold.co/900x280/0b1730/ffffff?text=YaneCode+Academy", use_container_width=True)
    st.markdown("### 🎯 Objectif")
    st.write(
        "Cette application propose 5 films similaires à partir du titre saisi par l'utilisateur."
    )
    st.markdown("### 🧠 Méthode utilisée")
    st.write("TF-IDF + Similarité cosinus sur les descriptions et les genres des films.")
    st.markdown("### 👨‍🏫 Formation")
    st.write("YaneCode Academy - Formation d'été 2026")


try:
    movies_df = load_data()
    vectorizer, tfidf_matrix = build_model(movies_df["content"])
except FileNotFoundError:
    st.error("Dataset introuvable. Vérifiez que le fichier movies_metadata.csv existe dans le même dossier que app.py.")
    st.stop()
except Exception as error:
    st.error(f"Erreur lors du chargement de l'application : {error}")
    st.stop()

st.markdown(
    f"""
    <div class="project-card">
        <h3>🔎 Rechercher un film</h3>
        <p class="small-note">
        Saisissez le titre d’un film, par exemple : <b>Toy Story</b>, <b>Jumanji</b>, <b>The Godfather</b>, <b>Batman</b>, <b>Avatar</b>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

col_input, col_button = st.columns([4, 1])
with col_input:
    movie_title = st.text_input("Titre du film", placeholder="Exemple : Toy Story")
with col_button:
    st.write("")
    st.write("")
    search_clicked = st.button("Recommander", use_container_width=True)

# Suggestions rapides
st.markdown("#### Suggestions rapides")
suggestion_cols = st.columns(5)
examples = ["Toy Story", "Jumanji", "The Godfather", "Batman", "Avatar"]
for col, example in zip(suggestion_cols, examples):
    with col:
        if st.button(example, use_container_width=True):
            movie_title = example
            search_clicked = True

if search_clicked:
    if not movie_title.strip():
        st.warning("Veuillez saisir le titre d'un film.")
    else:
        titles_list = movies_df["title"].tolist()
        movie_index, matched_title, exact_match = find_movie_index(movie_title, titles_list)

        if movie_index is None:
            st.error("Aucun film proche trouvé. Essayez un autre titre.")
        else:
            selected_movie = movies_df.iloc[movie_index]
            if not exact_match:
                st.info(f"Titre non trouvé exactement. Film le plus proche utilisé : **{matched_title}**")

            st.markdown("---")
            st.markdown("## 🎞️ Film sélectionné")
            selected_left, selected_right = st.columns([4, 1.25], gap="large")
            with selected_left:
                st.markdown(
                    f"""
                    <div class="movie-card">
                        <div class="movie-title">{selected_movie['title']}</div>
                        <div class="movie-meta">🎭 {selected_movie.get('genres_text', '')}</div>
                        <div class="movie-overview">{selected_movie['overview']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with selected_right:
                st.image(selected_movie["poster_url"], use_container_width=True)

            st.markdown("## ✅ Top 5 des films recommandés")
            recommendations = recommend_movies(movie_index, movies_df, tfidf_matrix, top_n=5)

            for rank, (_, movie) in enumerate(recommendations.iterrows(), start=1):
                display_movie_card(movie, rank)
else:
    st.markdown(
        """
        <div class="project-card">
            <h3>💡 Comment ça marche ?</h3>
            <p class="small-note">
            1. L'utilisateur saisit un titre de film.<br>
            2. L'application cherche le film dans le dataset.<br>
            3. Le texte du film est transformé en vecteur numérique avec TF-IDF.<br>
            4. La similarité cosinus compare ce film avec les autres films.<br>
            5. Les 5 films les plus proches sont affichés avec leurs affiches.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
