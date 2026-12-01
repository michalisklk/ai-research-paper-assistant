# AI Research Paper Assistant

A conversational research assistant built with Retrieval-Augmented Generation (RAG). It enables users to upload scientific PDFs, ask questions about their contents, and receive answers with paper-level and PDF-page citations.

The project implements two RAG pipelines and compares their retrieval quality, generation quality, and response latency using Ragas.

## Features

- **Basic RAG:** semantic search with OpenAI embeddings and ChromaDB.
- **Advanced RAG:** LLM-based query rewriting, retrieval of 15 candidates, and reranking to select the top 5 chunks.
- **Conversational RAG:** history-aware question contextualization and recent conversation context during answer generation.
- **Source citations:** references to retrieved PDF passages and page numbers, with citation-ID validation.
- **PDF ingestion:** upload and index papers through the Streamlit interface, with content hashing and stable chunk IDs to reduce duplicate indexing.
- **Evaluation:** compare Basic and Advanced RAG using Ragas metrics and response latency.
- **Docker support:** run the application with Docker Compose and persist the vector database in a named volume.

## Architecture

```mermaid
flowchart TD
    A[PDF documents] --> B[Text extraction and chunking]
    B --> C[OpenAI embeddings]
    C --> D[(ChromaDB)]
    E[User question] --> F[History-aware contextualization]
    F --> G{RAG pipeline}
    G -->|Basic| H[Semantic retrieval: top 5]
    G -->|Advanced| I[LLM query rewriting]
    I --> J[Semantic retrieval: top 15]
    D --> H
    D --> J
    J --> K[LLM reranking: top 5]
    H --> L[LLM answer generation]
    K --> L
    M[Recent conversation history] --> F
    M --> L
    L --> N[Answer and source citations]
```

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| LLM | OpenAI GPT-4.1 mini |
| Embeddings | OpenAI text-embedding-3-small |
| RAG framework | LangChain |
| Vector database | ChromaDB |
| PDF processing | PyPDF / LangChain PDF loader |
| Evaluation | Ragas |
| Interface | Streamlit |
| Containerization | Docker, Docker Compose |

## Benchmark Results

The initial benchmark used four research questions and the same document collection for both pipelines. Both pipelines supplied up to five chunks to the generation model. The advanced pipeline retrieved 15 candidates before reranking.

| Metric | Basic RAG | Advanced RAG |
|---|---:|---:|
| Faithfulness | 0.9437 | **1.0000** |
| Answer Relevancy | **0.7995** | 0.7967 |
| Context Precision | 0.7056 | **1.0000** |
| Context Recall | 1.0000 | 1.0000 |
| Average response latency | **5.72 s** | 9.02 s |

In this pilot, Advanced RAG improved context precision by 29.44 percentage points and faithfulness by 5.63 percentage points, with an increase in average response latency of about 3.30 seconds. Answer relevancy decreased slightly, while context recall remained unchanged.

These are preliminary results from a small benchmark, recorded before later citation, conversational, and deployment changes. They do not establish general superiority or guarantee future performance. The original measurements are available in `benchmark_results.csv`.

## Getting Started

### Prerequisites

- Docker Engine and Docker Compose, or Python 3.11 for local execution.
- An OpenAI API key with access to the configured models. Indexing, answering questions and evaluation can incur API charges.

Clone this repository and open its root directory. Create a `.env` file using `.env.example` as a template:

```dotenv
OPENAI_API_KEY=your_api_key_here
```

Never commit your real `.env` file.

### Run with Docker (recommended)

```bash
docker compose up --build -d
```

If your Docker installation requires elevated permissions, prefix Docker commands with `sudo`.

Open [http://localhost:8501](http://localhost:8501).

On a fresh installation, the vector database is empty. Upload scientific PDFs using the sidebar and click **Index documents** before asking research questions. The Docker configuration stores indexed vectors in a persistent named volume and uploaded PDFs in the host `documents/` directory.

To stop the application without removing the stored vectors:

```bash
docker compose down
```

### Run locally without Docker

```bash
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
source .venv/bin/activate
```

Install dependencies and launch the interface:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Upload and index PDFs through the interface before asking questions. Local execution uses a separate `Chroma_db/` directory rather than the Docker named volume.

## Example Questions

After indexing the relevant papers, try:

- What is Self-RAG?
- What are its main limitations?
- How does query rewriting improve retrieval?
- What are the two types of memory in the original RAG architecture?
- What is a Transformer?
- How does its attention mechanism work?

## Running the Evaluation

With the local Python environment configured and the relevant papers already indexed in the local database, run:

```bash
python benchmark.py
```

The benchmark evaluates both pipelines using Faithfulness, Answer Relevancy, Context Precision, Context Recall, and response latency. It writes the results to `benchmark_results.csv`.

The original evaluation questions concern the following papers (obtain PDFs from their respective sources):

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [Dense Passage Retrieval for Open-Domain Question Answering](https://arxiv.org/abs/2004.04906)
- [Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/abs/2312.10997)
- [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511)
- [Query Rewriting for Retrieval-Augmented Large Language Models](https://arxiv.org/abs/2305.14283)
- [RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://arxiv.org/abs/2309.15217)

An additional example for the interactive assistant is [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

## Project Structure

```text
.
├── app.py                   # Streamlit interface
├── main.py                  # RAG pipelines and answer generation
├── advanced_rag.py          # Query rewriting, reranking and contextualization
├── ingestion.py             # PDF upload and indexing
├── evaluation.py            # Ragas metrics
├── benchmark.py             # Pipeline comparison
├── benchmark_results.csv    # Pilot benchmark results
├── requirements.txt         # Python dependencies
├── Dockerfile               # Application image
├── docker-compose.yml       # Container configuration
├── .dockerignore
├── .gitignore
├── .env.example
└── README.md
```

PDFs, the local vector database, virtual environments, and credentials are excluded from version control.

## Limitations

- The pilot benchmark contains only four questions; broader evaluation is needed.
- Query rewriting and reranking add API calls, latency and cost.
- Conversation context is limited to the six most recent messages in the active Streamlit session.
- Citation-ID validation confirms that references correspond to retrieved chunks, not that every scientific claim is correct.
- The PDF loader depends on extractable text; scanned PDFs may require OCR, which is not implemented.
- Duplicate detection for previously indexed legacy files depends on those original files remaining available and unchanged.
- The application is intended as a local portfolio project, not a production-ready multi-user service.

## Project Status

Implemented as a portfolio project exploring RAG engineering, retrieval optimization, LLM evaluation, conversational interfaces and containerized deployment.
