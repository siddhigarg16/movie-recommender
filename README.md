# Utility-Based Movie Recommender

Content-based recommender on TMDB 5000: bag-of-words tag vectors ranked by cosine-similarity utility,
with BFS, DFS, UCS and IDS compared on a 5-nearest-neighbour similarity graph.

## Run
    pip install -r requirements.txt
    streamlit run app.py
    python evaluate.py

## Measured results
```
Movies: 4769

Precision@10      >=1 shared genre   >=2 shared genres
Bag-of-words         70.0%              25.9%
TF-IDF               70.4%              26.3%
Random               50.2%              11.0%

Search   >=1 genre   overlap with direct top-10   mean ms
BFS         66.0%               56.4%              0.01
DFS         61.4%               24.7%              0.01
UCS         67.3%               56.7%              0.02
IDS         66.0%               56.4%              0.02

Ranking latency: 0.74 ms per query
```

## Method and limits
- Relevance is a proxy (shared genres), not user judgement. Genres are removed from the features during
  evaluation; the app includes them, so these scores do not measure the app's exact feature set.
- Collaborative and hybrid filtering are not benchmarked: this dataset has no per-user ratings.

## Research Paper
[Read the paper](docs/paper.pdf)
