# RAG with MongoDB Atlas

[![Credly Badge](https://img.shields.io/badge/Credly-Building%20RAG%20Apps%20Using%20MongoDB-FF6B00?logo=credly&logoColor=white)](https://www.credly.com/badges/3dca61bd-8301-4e26-a284-e00af01c47b9/public_url)
[![Course](https://img.shields.io/badge/MongoDB%20University-RAG%20with%20MongoDB-00ED64?logo=mongodb&logoColor=white)](https://learn.mongodb.com/courses/rag-with-mongodb)
[![MongoDB Atlas](https://img.shields.io/badge/MongoDB%20Atlas-Vector%20Search-47A248?logo=mongodb&logoColor=white)](https://www.mongodb.com/products/platform/atlas-vector-search)

Comprehensive course notes, technical whitepaper, and hands-on lab implementations for **MongoDB University's *RAG with MongoDB*** course. This repository documents how to build an end-to-end **Retrieval-Augmented Generation (RAG)** application using **MongoDB Atlas Vector Search**, **LangChain (LCEL)**, **Voyage AI embeddings**, and **OpenAI**.

---

## Architecture Overview

```mermaid
flowchart TB
    subgraph Ingestion ["1. Ingestion Pipeline (lab/load_data.py)"]
        direction LR
        A["Raw PDF<br/>(The Little MongoDB Book)"] --> B["PyPDFLoader<br/>+ Sanitize (>20 words)"]
        B --> C["LLM Metadata Tagger<br/>(title, keywords, hasCode)"]
        C --> D["RecursiveCharacterTextSplitter<br/>(size=500, overlap=150)"]
        D --> E["VoyageAIEmbeddings"]
        E --> F[("MongoDB Atlas<br/>chunked_data<br/>(170 Docs)")]
    end

    subgraph RetrievalGen ["2. Retrieval & Generation Pipeline (lab/demo.py)"]
        direction LR
        Q["User Query"] --> QE["VoyageAIEmbeddings"]
        QE --> VS["Atlas Vector Search<br/>($vectorSearch, k=3)"]
        F -.->|"Top-k Chunks"| VS
        VS --> P["PromptTemplate<br/>(Grounded Guardrails)"]
        Q --> P
        P --> LLM["ChatOpenAI<br/>(temperature=0)"]
        LLM --> OUT["StrOutputParser<br/>(Grounded Answer)"]
    end
```

---

## Repository Contents

### Technical Whitepaper
* **[`docs/WHITEPAPER.md`](./docs/whitepaper.md)** — Publication-ready technical whitepaper covering RAG fundamentals, chunking trade-offs, Atlas Vector Search indexing, diagnostics, and 2026 Python ecosystem updates (`langchain-mongodb`, `langchain-voyageai`, hybrid search, and reranking).

### Unit-by-Unit Course Notes
| Unit | Topic | Highlights |
| :--- | :--- | :--- |
| **[Unit 1](./notes/unit-01-identify-rag-architecture.md)** | **Identify RAG Architecture** | Why LLMs hallucinate (private data, stale data, context window limits), embedding vs. generative models, managed services (Amazon Bedrock) vs. frameworks (LangChain, LlamaIndex, Semantic Kernel), LCEL setup. |
| **[Unit 2](./notes/unit-02-describe-chunking-strategies.md)** | **Describe Chunking Strategies** | 3-step ingestion flow, PDF sanitization, LLM metadata tagging (`title`, `keywords`, `hasCode`), chunk size/overlap/splitting techniques, *needle in a haystack* test, Atlas Triggers for freshness. |
| **[Unit 3](./notes/unit-03-create-a-rag-application.md)** | **Create a RAG Application** | Atlas Vector Search index definitions, `MongoDBAtlasVectorSearch` retriever, metadata pre-filtering (`hasCode`), `similarity_score_threshold`, prompt engineering guardrails, LCEL chaining. |

### Hands-On Lab ([`lab/README.md`](./lab/README.md))
* **Part 1 — Ingestion (`lab/load_data.py`):** Loads *The Little MongoDB Book* (36 pages), filters empty pages, extracts structured metadata via `gpt-4o-mini`, chunks with `RecursiveCharacterTextSplitter`, and stores **170 vectorized documents** in `langchain_demo.chunked_data` (verified via `mongosh`).
* **Part 2 — Retrieval (`lab/demo.py`):** Connects to `vector_index` via `MongoDBAtlasVectorSearch.from_connection_string()` and retrieves the top-3 semantically similar chunks with metadata.
* **Part 3 — Answer Generation (`lab/demo.py`):** Wires the retriever into an LCEL chain (`retrieve | custom_rag_prompt | llm | response_parser`) and validates both in-domain accuracy (*MongoDB 4.0 ACID transactions*) and out-of-domain refusal (*"Why is the sky blue?" $\rightarrow$ "I don't know."*).

---

## Quickstart

### 1. Clone & Install Dependencies
```bash
git clone [https://github.com/dhyaan-satheesh/rag-with-mongodb.git](https://github.com/dhyaan-satheesh/rag-with-mongodb.git)
cd rag-with-mongodb
python -m venv .venv
source .venv/bin/activate   # On Windows (Git Bash): source .venv/Scripts/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and populate your credentials:
```env
CONNECTION_STRING="mongodb+srv://<user>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority"
VOYAGE_API_KEY="your-voyage-api-key"
OPENAI_API_KEY="your-openai-api-key"
```

### 3. Create the Atlas Vector Search Index
Create a Vector Search index named `vector_index` on `langchain_demo.chunked_data`:
```json
{
  "fields": [
    {
      "numDimensions": 1024,
      "path": "embedding",
      "similarity": "cosine",
      "type": "vector"
    },
    {
      "path": "hasCode",
      "type": "filter"
    }
  ]
}
```
*(Ensure `numDimensions` matches your chosen Voyage AI embedding model—`1024` is the default for `voyage-3.5-lite`.)*

### 4. Run the Pipeline
```bash
# Step 1: Ingest, tag, chunk, embed, and store in Atlas
python lab/load_data.py

# Step 2: Run retrieval and grounded answer generation
python lab/demo.py
```

---

## Key Engineering Takeaways
* **Unified Data & Vector Layer:** Storing text chunks, structured metadata, and vector embeddings in the same MongoDB document eliminates sync overhead and unlocks native metadata pre-filtering.
* **Embedding Model Parity:** Ingestion and query-time retrieval must always use the **exact same embedding model and dimensionality**.
* **Prompt Guardrails:** Combining `temperature=0` with explicit refusal instructions prevents hallucinations on out-of-domain queries.
* **Modern Python Stack:** Prefer standalone packages (`langchain-mongodb`, `langchain-voyageai`, `langchain-openai`, `langchain-text-splitters`, `langchain-core`) over the deprecated `langchain-community` package.