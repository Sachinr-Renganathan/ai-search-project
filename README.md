# AI Semantic Search using Endee Vector Database

## Overview

This project demonstrates semantic search using vector embeddings.

Users can input a query, and the system retrieves the most relevant document using similarity search.

## Features

- AI-based semantic search
- Uses embeddings for meaning-based matching
- Fast retrieval of relevant data

## Technologies Used

- Python
- Streamlit
- Sentence Transformers
- NumPy
- Scikit-learn

## System Architecture

User Query → Embedding Model → Vector Search → Result

## Setup Instructions

1. Clone the repository
2. Install dependencies:
   pip install -r requirements.txt

3. Generate embeddings:
   python embed_store.py

4. Run the app:
   streamlit run app.py

## Use Case

This project can be used for:

- Study material search
- FAQ systems
- Document retrieval systems
