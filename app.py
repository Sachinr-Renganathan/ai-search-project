import streamlit as st
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Page settings
st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="wide")

# Load data
with open("data/notes.txt", "r") as f:
    documents = f.read().split("\n")

embeddings = np.load("embeddings.npy")

model = SentenceTransformer('all-MiniLM-L6-v2')

# Title
st.title("🤖 AI Chatbot (RAG using Endee Concept)")
st.caption("Ask questions from your study notes")

# 🔥 Store chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# 🔥 Show previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 🔥 User input (chat box)
if prompt := st.chat_input("Ask something..."):
    
    # Show user message
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Convert query → embedding
    query_embedding = model.encode([prompt])
    similarity = cosine_similarity(query_embedding, embeddings)
    index = similarity.argmax()

    answer = documents[index]

    # Show AI response
    with st.chat_message("assistant"):
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})