
import faiss
import numpy as np
import pickle
import os

from src.embeddings import embeddings
from src.chunking import all_chunks

# Convert embeddings into float32
vectors = np.array(embeddings).astype("float32")

# Create FAISS index
dimension = vectors.shape[1]
index = faiss.IndexFlatL2(dimension)

# Add vectors to index
index.add(vectors)

# Create folder
os.makedirs("models/faiss_index", exist_ok=True)

# Save FAISS index
faiss.write_index(index, "models/faiss_index/index.faiss")

# Save chunk information
with open("models/faiss_index/chunks.pkl", "wb") as file:
    pickle.dump(all_chunks, file)

print("FAISS index created successfully!")
print("Total vectors:", index.ntotal)
