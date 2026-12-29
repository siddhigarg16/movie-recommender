"""Offline evaluation. Genres are removed from the features and used only as labels."""
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from recommender import Recommender
from search import STRATEGIES, build_graph


def precision(rec, lists, min_shared):
    genres = [set(g) for g in rec.df.genre_list]
    return np.mean([len(genres[q] & genres[j]) >= min_shared for q, found in lists for j in found])


rec = Recommender(use_genres=False)
tfidf = Recommender(use_genres=False, vectorizer=TfidfVectorizer(max_features=5000, stop_words="english"))
queries = range(len(rec.titles))
rng = np.random.default_rng(0)

print(f"Movies: {len(rec.titles)}\n\nPrecision@10      >=1 shared genre   >=2 shared genres")
for label, lists in [
    ("Bag-of-words", [(q, rec.top(q)) for q in queries]),
    ("TF-IDF", [(q, tfidf.top(q)) for q in queries]),
    ("Random", [(q, rng.choice(len(rec.titles), 10, replace=False)) for q in queries]),
]:
    print(f"{label:<18}{precision(rec, lists, 1):>8.1%}{precision(rec, lists, 2):>19.1%}")

graph = build_graph(rec)
sample = rng.choice(len(rec.titles), 300, replace=False)
print("\nSearch   >=1 genre   overlap with direct top-10   mean ms")
for name, search in STRATEGIES.items():
    start = time.perf_counter()
    lists = [(int(q), search(graph, int(q))) for q in sample]
    ms = (time.perf_counter() - start) / len(sample) * 1000
    overlap = np.mean([len(set(found) & set(rec.top(q))) / 10 for q, found in lists])
    print(f"{name:<9}{precision(rec, lists, 1):>8.1%}{overlap:>20.1%}{ms:>18.2f}")

start = time.perf_counter()
for q in sample:
    rec.top(int(q))
print(f"\nRanking latency: {(time.perf_counter() - start) / len(sample) * 1000:.2f} ms per query")
