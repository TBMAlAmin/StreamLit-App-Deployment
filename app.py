import streamlit as st
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Document Similarity App")

st.title("📄 Document Similarity Search")

email = st.text_input("UDST Email")
query = st.text_input("Search Query")

with open("documents.txt", "r", encoding="utf-8") as f:
    documents = f.read().splitlines()

embeddings = np.load("embeddings.npy")

if st.button("Search"):
    if not email:
        st.error("Please enter your UDST email")
    elif not query:
        st.error("Please enter a search query")
    else:
        query_embedding = np.random.rand(1, embeddings.shape[1]).astype(np.float32)
        similarities = cosine_similarity(query_embedding, embeddings)[0]
        best_idx = similarities.argmax()
        st.success("Most similar document:")
        st.write(documents[best_idx])