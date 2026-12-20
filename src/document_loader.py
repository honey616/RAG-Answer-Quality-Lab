
import os
from pypdf import PdfReader

folder_path = "data/documents"

documents = []

for file_name in os.listdir(folder_path):

    if file_name.endswith(".pdf"):

        file_path = os.path.join(folder_path, file_name)

        reader = PdfReader(file_path)

        text = ""

        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"

        documents.append({
            "file_name": file_name,
            "text": text
        })

        print("Processed:", file_name)

print("\nTotal documents:", len(documents))

if documents:
    print("\nExtracted text:")
    print(documents[0]["text"][:1000])
