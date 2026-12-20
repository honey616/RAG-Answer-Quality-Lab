
from src.document_loader import documents

chunk_size = 500
overlap = 100

all_chunks = []

for document in documents:
    text = document["text"]
    file_name = document["file_name"]

    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk_text = text[start:end]

        all_chunks.append({
            "file_name": file_name,
            "text": chunk_text
        })

        start += chunk_size - overlap

print("Total chunks:", len(all_chunks))

print("\nFirst chunk:")
print(all_chunks[0]["text"])
