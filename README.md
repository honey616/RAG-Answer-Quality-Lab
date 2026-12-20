# RAG Answer Quality Lab

An AI-powered Retrieval-Augmented Generation (RAG) application that
answers questions about Python and Data Science using a collection of
PDF documents. It retrieves relevant information from a FAISS vector
index and uses the Groq API to generate clear answers.

## Live Demo

Try the deployed application here: [RAG Answer Quality Lab --- Streamlit
App](https://rag-answer-quality-lab-at8wft7e9mybfpwqrdghvi.streamlit.app/)

## Project Overview

The goal of this project is to build a small knowledge assistant that
can answer technical questions from a curated document collection and
evaluate retrieval and answer quality.

### Main Features

-   **PDF-based knowledge base:** Uses a collection of 20 PDF documents
    covering Python and Data Science topics.
-   **Semantic search:** Uses the
    `sentence-transformers/all-MiniLM-L6-v2` embedding model to convert
    text and questions into vectors.
-   **FAISS retrieval:** Searches the pre-built FAISS index to find
    relevant document chunks.
-   **LLM answer generation:** Uses the Groq API through its
    OpenAI-compatible client to generate answers using retrieved
    context.
-   **Web fallback:** The RAG pipeline can use DuckDuckGo search when
    configured and when the PDF context is insufficient.
-   **Evaluation dashboard:** Displays evaluation metrics and
    question-wise results from the evaluation CSV.

## Technology Stack

  Area                   Tools
  ---------------------- ----------------------------------------------
  Programming language   Python
  User interface         Streamlit
  LLM provider           Groq API
  Embedding model        Sentence Transformers --- `all-MiniLM-L6-v2`
  Vector search          FAISS
  Data handling          NumPy, Pandas
  Evaluation             Scikit-learn
  Visualisation          Plotly
  PDF processing         pypdf
  Optional web search    DuckDuckGo Search (DDGS)

## Project Structure

``` text
RAG_Answer_Quality_Lab/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── data/
│   └── documents/              # Source PDF knowledge base
│
├── models/
│   └── faiss_index/
│       ├── index.faiss         # FAISS vector index
│       └── chunks.pkl          # Text chunks and metadata
│
├── src/
│   ├── chunking.py
│   ├── document_loader.py
│   ├── embeddings.py
│   ├── evaluation.py
│   ├── rag_pipeline.py
│   ├── retrieval.py
│   └── vector_store.py
│
└── evaluation/
    ├── test_questions.csv
    └── evaluation_results.csv
```

*The exact files present in the repository may vary as the project is
updated.*

## How the Application Works

1.  **Document loading:** PDF documents are read from the knowledge
    base.
2.  **Chunking:** The extracted text is divided into smaller chunks for
    retrieval.
3.  **Embedding:** Each chunk is converted into a numerical vector using
    `all-MiniLM-L6-v2`.
4.  **Indexing:** The vectors are stored in a FAISS index, with the
    corresponding chunks and metadata saved separately.
5.  **Retrieval:** When a user asks a question, the same embedding model
    converts the question into a vector. FAISS retrieves the most
    relevant chunks.
6.  **Generation:** The retrieved context is passed to the Groq-hosted
    language model to generate an answer.
7.  **Evaluation:** The evaluation module measures retrieval and
    answer-quality indicators using the configured test questions.

## Run Locally

### 1. Clone the repository

``` bash
git clone https://github.com/honey616/RAG-Answer-Quality-Lab.git
cd RAG-Answer-Quality-Lab
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

``` powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

``` bash
pip install -r requirements.txt
```

### 4. Configure the Groq API key

Create a `.env` file in the project root:

``` env
GROQ_API_KEY=your_groq_api_key
```

Do not commit `.env` or share your API key publicly.

### 5. Run the Streamlit application

``` bash
python -m streamlit run app.py
```

Open the local URL shown in the terminal.

## Streamlit Community Cloud Deployment

1.  Push the project to a public GitHub repository.
2.  Open [Streamlit Community Cloud](https://share.streamlit.io/).
3.  Create a new app and select this GitHub repository, branch `main`,
    and `app.py`.
4.  Open the app settings and add the API key under **Secrets** in TOML
    format:

``` toml
GROQ_API_KEY = "your_groq_api_key"
```

5.  Save the secrets and allow the app to restart.

The embedding model `sentence-transformers/all-MiniLM-L6-v2` is
downloaded by Sentence Transformers when it is not already cached. The
FAISS index and `chunks.pkl` must be present in the deployed repository
at the paths expected by `src/retrieval.py`.

## Evaluation

The project includes an evaluation module and a set of test questions.

-   Test questions are stored in `evaluation/test_questions.csv`.
-   Evaluation code is in `src/evaluation.py`.
-   Results are written to `evaluation/evaluation_results.csv` when the
    evaluation process completes.

The Streamlit **Evaluation Dashboard** reads the results CSV and
presents available metrics, charts, and question-wise results.

To run evaluation, open the app and use **Evaluation Dashboard → Run
Evaluation**. Ensure the test-question file and required API secret are
available before running it.

## Current Scope and Limitations

-   The assistant is designed for Python and Data Science-related
    questions represented in its knowledge base.
-   Answer quality depends on the coverage and quality of the source
    PDFs, chunking, retrieval relevance, and the language model
    response.
-   The first deployment may take longer because the embedding model
    needs to download.
-   Streamlit Community Cloud has limited resources; large models or
    indexes may require additional memory and startup time.
-   Evaluation scores are indicators based on the project's test set and
    should not be treated as a guarantee that every answer is correct.

## What I Learned

Through this project, I practised:

-   Building a complete RAG workflow from document loading to answer
    generation.
-   Working with text embeddings and FAISS vector search.
-   Connecting a hosted LLM through an API.
-   Building an interactive Streamlit application.
-   Evaluating retrieval and generated answers using a test set.
-   Deploying a Python application using GitHub and Streamlit Community
    Cloud.

## Future Improvements

-   Expand and improve the PDF knowledge base.
-   Add more diverse test questions and stronger evaluation methods.
-   Improve retrieval quality through chunking and ranking experiments.
-   Add answer-grounding checks and clearer handling of questions
    outside the project scope.
-   Monitor latency, API usage, and deployment performance.

## Author

**Honey Upadhyay**\
B.Tech --- Computer Science\
GitHub: [honey616](https://github.com/honey616)

------------------------------------------------------------------------

If you find an issue or have a suggestion, feel free to open an issue in
the repository.
