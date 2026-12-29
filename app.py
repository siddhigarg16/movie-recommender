import streamlit as st

from recommender import Recommender
from search import STRATEGIES, build_graph


@st.cache_resource
def load():
    rec = Recommender()
    return rec, build_graph(rec)


st.title("Utility-Based Movie Recommender")
rec, graph = load()
title = st.selectbox("Pick a movie", sorted(rec.titles), index=None)

if title:
    q = rec.index[title]
    ranked, compare = st.tabs(["Recommendations", "Compare search strategies"])
    with ranked:
        st.table([{"Movie": t, "Utility": round(s, 3)} for t, s in rec.recommend(title)])
    with compare:
        for column, (name, search) in zip(st.columns(4), STRATEGIES.items()):
            column.subheader(name)
            for j in search(graph, q):
                column.write(f"{rec.titles[j]} ({rec.similarity[q, j]:.2f})")
