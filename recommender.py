"""Content-based recommender: bag-of-words tags ranked by cosine-similarity utility."""
import ast
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path(__file__).parent / "data"


def names(value, limit=None):
    return [d["name"].replace(" ", "").lower() for d in ast.literal_eval(value)][:limit]


def director(value):
    return [d["name"].replace(" ", "").lower() for d in ast.literal_eval(value) if d["job"] == "Director"]


def load_movies():
    movies = pd.read_csv(DATA / "tmdb_5000_movies.csv")
    credits = pd.read_csv(DATA / "tmdb_5000_credits.csv").drop(columns="title")
    df = movies.merge(credits, left_on="id", right_on="movie_id")
    df = df.dropna(subset=["overview"])
    df = df[df.genres != "[]"].drop_duplicates("title").reset_index(drop=True)
    df["genre_list"] = df.genres.apply(names)
    return df


class Recommender:
    def __init__(self, use_genres=True, vectorizer=None):
        self.df = load_movies()
        parts = [
            self.df.keywords.apply(names),
            self.df.overview.str.lower().str.split(),
            self.df.cast.apply(names, limit=3),
            self.df.crew.apply(director),
        ]
        if use_genres:
            parts.append(self.df.genre_list)
        tags = [" ".join(w for group in row for w in group) for row in zip(*parts)]
        vectorizer = vectorizer or CountVectorizer(max_features=5000, stop_words="english")
        self.similarity = cosine_similarity(vectorizer.fit_transform(tags))
        self.titles = self.df.title.tolist()
        self.index = {t: i for i, t in enumerate(self.titles)}

    def top(self, i, n=10):
        """Indices of the n highest-utility movies, excluding the query."""
        order = (-self.similarity[i]).argsort(kind="stable")
        return [int(j) for j in order if j != i][:n]

    def recommend(self, title, n=10):
        i = self.index[title]
        return [(self.titles[j], float(self.similarity[i, j])) for j in self.top(i, n)]
