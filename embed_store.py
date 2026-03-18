from sentence_transformers import SentenceTransformer
import numpy as np

# Load documents
with open("data/notes.txt", "r") as f:
    documents = f.read().split("\n")

# Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Convert text to embeddings
embeddings = model.encode(documents)

# Save embeddings
np.save("embeddings.npy", embeddings)

print("Embeddings created successfully!")