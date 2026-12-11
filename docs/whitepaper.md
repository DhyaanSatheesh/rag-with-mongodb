# Retrieval-Augmented Generation (RAG) with MongoDB Atlas: Technical Whitepaper

**Author:** Dhyaan Satheesh Pisharady  
**Course:** RAG with MongoDB (MongoDB University)  
**Stack:** Python 3.10+, MongoDB Atlas Vector Search, PyMongo, LangChain (LCEL), Voyage AI, OpenAI  
**Edition:** December 2026 (Updated for standalone LangChain packages & Voyage AI production patterns)

---

## 1. Executive Summary

Large Language Models (LLMs) are trained on vast public corpora, yet their parametric memory is fundamentally static and opaque. When deployed on enterprise or domain-specific workloads, standalone LLMs suffer from **hallucinations** driven by three structural constraints: lack of access to private data, stale training cutoffs, and finite context windows.

**Retrieval-Augmented Generation (RAG)** resolves these constraints by decoupling *reasoning* (the generative LLM) from *knowledge storage* (an external vector database). At query time, a RAG system retrieves only the most semantically relevant passages from an authoritative corpus and injects them into the prompt as grounded context.

Using **MongoDB Atlas Vector Search**, operational documents, structured metadata, and high-dimensional vector embeddings coexist in a single unified document database. This eliminates the synchronization overhead of maintaining a separate vector store alongside an operational database while unlocking native **metadata pre-filtering**, **hybrid search**, and event-driven **Atlas Triggers**.

---

## 2. Theoretical Foundation: Why RAG?

Viewing a standalone LLM is akin to looking at a **pixelated image of the entire internet**: broad outlines are visible, but fine-grained specifics blur when you zoom in. RAG sharpens that image at inference time.

| LLM Limitation | Mechanism of Failure | RAG Mitigation |
| :--- | :--- | :--- |
| **Insufficient / Private Data** | Trained exclusively on public data; no visibility into internal wikis, proprietary PDFs, or operational records. | Retrieves private, domain-specific chunks at query time and injects them into the prompt. |
| **Stale Knowledge** | Weights are frozen at a training cutoff date; models cannot reflect recent developments without costly retraining. | Updates the external Atlas collection continuously via scheduled pipelines or Atlas Triggers. |
| **Context Window & Token Limits** | Prompts have a finite token limit (1 token $\approx$ 4 characters). Exceeding it causes early token truncation or mid-sentence cutoff; even 100K+ windows suffer from latency, cost, and "lost in the middle" attention degradation. | Retrieves only the top-$k$ high-signal chunks, keeping prompts compact, fast, and focused. |

### The Dual-Model Architecture
A RAG system relies on **two distinct model classes**:
1. **Embedding Model** (e.g., Voyage AI `voyage-3.5-lite`): Encodes text chunks and user queries into dense numerical vectors that capture semantic meaning.
2. **Generative Model** (e.g., OpenAI `gpt-4o-mini`): Synthesizes a coherent, human-like answer grounded strictly in the retrieved context.

---

## 3. System Architecture & Integration Tiers

MongoDB Atlas Vector Search supports three architectural tiers depending on infrastructure ownership requirements:

```mermaid
flowchart TB
    Atlas["MongoDB Atlas Vector Search"] --> T1["Tier 1: Fully Managed<br/>(Amazon Bedrock Knowledge Bases)"]
    Atlas --> T2["Tier 2: AI Frameworks<br/>(LangChain, LlamaIndex, Semantic Kernel)"]
    Atlas --> T3["Tier 3: Home-Grown<br/>(Direct PyMongo + $vectorSearch)"]

    T1 --> D1["S3 -> Auto-Chunk/Embed -> Atlas -> Bedrock Agent"]
    T2 --> D2["Declarative LCEL Pipelines (Course & Lab Stack)"]
    T3 --> D3["Full Control over Aggregation Pipelines & APIs"]
```

### End-to-End Pipeline (Implemented in `lab/`)
The reference implementation separates into an **offline ingestion pipeline** (`lab/load_data.py`) and an **online retrieval-and-generation pipeline** (`lab/demo.py`):

```mermaid
flowchart TB
    subgraph Ingestion ["1. Offline Ingestion Pipeline (lab/load_data.py)"]
        direction LR
        A["Source PDF<br/>(The Little MongoDB Book,<br/>36 Pages)"] --> B["PyPDFLoader<br/>+ Sanitize (>20 words)"]
        B --> C["LLM Metadata Tagger<br/>(gpt-4o-mini:<br/>title, keywords, hasCode)"]
        C --> D["RecursiveCharacterTextSplitter<br/>(size=500, overlap=150)"]
        D --> E["VoyageAIEmbeddings<br/>(voyage-3.5-lite)"]
        E --> F[("MongoDB Atlas<br/>langchain_demo.chunked_data<br/>170 Documents")]
    end

    subgraph Query ["2. Online Retrieval & Generation Pipeline (lab/demo.py)"]
        direction LR
        Q["User Query"] --> QE["VoyageAIEmbeddings<br/>(Same Model)"]
        QE --> VS["$vectorSearch<br/>(vector_index, k=3)"]
        F -.->|"Top-k Chunks + Metadata"| VS
        VS --> FMT["Format Context<br/>(Join with '\\n\\n')"]
        FMT --> PR["PromptTemplate<br/>(Grounded Guardrails)"]
        Q -->|"RunnablePassthrough"| PR
        PR --> LLM["ChatOpenAI<br/>(temperature=0)"]
        LLM --> OUT["StrOutputParser<br/>(Final Answer)"]
    end
```

---

## 4. Data Ingestion, Sanitization & Chunking Engineering

Retrieval quality sets the upper bound on generation quality. Ingestion follows a structured three-stage workflow: **Identify $\rightarrow$ Prepare (Sanitize, Enrich, Chunk, Embed) $\rightarrow$ Store**.

### 4.1 Sanitization & Multi-Format Normalization
* **Noise Removal:** Generating embeddings for empty cover pages, boilerplate footers, or sensitive records wastes API spend and pollutes the vector space. In `lab/load_data.py`, pages with $\le 20$ words are filtered out prior to processing.
* **Format Unification:** When ingesting heterogeneous sources (e.g., PDFs + HTML + Markdown), converting all inputs into a single intermediate format such as **Markdown** simplifies downstream parsing and preserves structural headers.

### 4.2 Chunking Strategy Design
Even with modern 100K+ context windows, chunking remains essential to pass the **Needle in a Haystack test**—ensuring the LLM receives focused, high-signal passages without drowning in irrelevant tokens.

Every chunking strategy balances three tunable parameters:

| Parameter | Definition | Course / Lab Setting | Trade-offs & Tuning Guidance |
| :--- | :--- | :--- | :--- |
| **Chunk Size** | Maximum tokens/characters per chunk | `500` | Must be far smaller than the LLM context window since multiple chunks + metadata are sent together. Smaller chunks increase precision but raise total document count and storage overhead. |
| **Chunk Overlap** | Shared tokens between adjacent chunks | `150` (30%) | Prevents ideas straddling a boundary from being severed. Higher overlap improves contextual continuity at the cost of controlled duplication. |
| **Splitting Technique** | Rule determining chunk boundaries | `RecursiveCharacterTextSplitter` | Ranges from naive (fixed character/token) to recursive (paragraphs $\rightarrow$ sentences $\rightarrow$ words) to semantic (embedding-based boundary detection) or LLM-summarized code chunks. |

### 4.3 LLM-Powered Metadata Enrichment
Before splitting, `create_metadata_tagger` uses `gpt-4o-mini` (`temperature=0`) with a strict JSON schema to extract structured attributes from each page:
* `title` (`string`): Section or document title.
* `keywords` (`array[string]`): Key domain terms.
* `hasCode` (`boolean`): Flags whether the passage contains code snippets.

Because metadata is generated *before* `text_splitter.split_documents(docs)`, every resulting chunk inherits its parent page's structured metadata alongside PDF provenance (`source`, `page`, `page_label`, `total_pages`).

---

## 5. Unified Document Schema & Atlas Vector Indexing

### 5.1 Stored Document Structure (`langchain_demo.chunked_data`)
Ingesting *The Little MongoDB Book* produces **170 documents** in MongoDB Atlas. Each document unifies four logical layers:

```javascript
{
  _id: ObjectId("66ac02b453c5b192f3568b6e"),
  // 1. Core Content
  text: "About This Book\nLicense\nThe Little MongoDB Book is licensed...",
  // 2. Vector Representation (1024-dim for default voyage-3.5-lite)
  embedding: [0.020027318969368935, /* ... */],
  // 3. LLM-Extracted Metadata (Filterable)
  title: "The Little MongoDB Book",
  keywords: ["MongoDB", "Karl Seguin", "Asya Kamsky", "6.0"],
  hasCode: true,
  // 4. Source Provenance
  source: "/lab/mongodb.pdf",
  total_pages: 36,
  page: 1,
  page_label: "1"
}
```

### 5.2 Atlas Vector Search Index Definition (`vector_index`)
To enable `$vectorSearch` and metadata pre-filtering, define the following index on `chunked_data`:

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

> **Critical Rule — Embedding & Dimension Parity:** `numDimensions` must exactly match the embedding model's output (`1024` is the default for `voyage-3.5-lite`, which also supports Matryoshka dimensions of `256`, `512`, and `2048`, plus `int8`/`binary` quantization). Furthermore, **ingestion and query-time retrieval must always use the exact same embedding model**.

---

## 6. Retrieval & Grounded Generation (LCEL)

### 6.1 Retrieval Modes in `MongoDBAtlasVectorSearch`
* **Standard Similarity (`search_type="similarity"`):** Returns top-$k$ nearest neighbors (e.g., `k=3`).
* **Metadata Pre-Filtering (`pre_filter`):** Filters on indexed `filter` fields *before* executing vector similarity search (e.g., `{"hasCode": {"$eq": False}}`), reducing vector scan volume and improving latency.
* **Score Thresholding (`search_type="similarity_score_threshold"`):** Discards chunks scoring below `score_threshold`. Because LangChain normalizes vector scores differently than raw Atlas scores, thresholds (e.g., `0.01`) should be tuned empirically.

### 6.2 Prompt Engineering & LCEL Chain Composition
Using **LangChain Expression Language (LCEL)**, the retriever, prompt template, generative LLM, and string output parser are composed with the pipe operator (`|`)—analogous to Linux pipes or MongoDB Aggregation Pipelines:

```python
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_openai import ChatOpenAI
from langchain_voyageai import VoyageAIEmbeddings

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3},
)

template = """
Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Do not answer the question if there is no given context.
Do not answer the question if it is not related to the context.
Do not give recommendations to anything other than MongoDB.
Context:
{context}
Question: {question}
"""

custom_rag_prompt = PromptTemplate.from_template(template)

retrieve = {
    "context": retriever | (lambda docs: "\n\n".join([d.page_content for d in docs])),
    "question": RunnablePassthrough(),
}

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
response_parser = StrOutputParser()

rag_chain = retrieve | custom_rag_prompt | llm | response_parser
```

### 6.3 Empirical Verification Results
Testing the completed chain (`lab/demo.py`) against both in-domain and out-of-domain queries confirms groundedness and hallucination resistance:

| Test Case | Query | System Output | Verification Outcome |
| :--- | :--- | :--- | :--- |
| **In-Domain** | *"When did MongoDB begin supporting multi-document transactions?"* | *"MongoDB began supporting multi-document transactions in version 4.0, which was released in June 2018"* | Accurately grounded in retrieved page 31 chunk. |
| **Out-of-Domain** | *"Why is the sky blue?"* | *"I don't know."* | Prompt guardrails + `temperature=0` successfully prevented hallucination. |

---

## 7. 2026 Production Best Practices & Ecosystem Modernization

When migrating this course architecture from a lab prototype to a 2026 production deployment, apply the following upgrades:

1. **Eliminate `langchain-community` Dependencies:**
   `langchain-community` is sunset and emits deprecation warnings. Use standalone integration packages exclusively:
   * `langchain-mongodb` (`MongoDBAtlasVectorSearch`, `MongoDBAtlasHybridSearchRetriever`)
   * `langchain-voyageai` (`VoyageAIEmbeddings`, `VoyageAIRerank`)
   * `langchain-openai` (`ChatOpenAI`)
   * `langchain-text-splitters` (`RecursiveCharacterTextSplitter`)
   * `langchain-core` (`PromptTemplate`, `RunnablePassthrough`, `StrOutputParser`)
2. **Adopt Hybrid Search (Vector + BM25):**
   Pure vector search excels at semantic intent but can miss exact identifiers (error codes, SKUs, version numbers). Combine Atlas Vector Search with Atlas Full-Text Search using `MongoDBAtlasHybridSearchRetriever` and Reciprocal Rank Fusion (RRF).
3. **Add Two-Stage Retrieval with Reranking:**
   Retrieve a wider candidate pool (`k=20`) from Atlas, then apply a cross-encoder reranker (e.g., Voyage AI `rerank-2.5-lite`) to promote the top `k=3`–`5` most relevant chunks before passing them to the LLM.
4. **Automate Data Freshness:**
   Replace destructive `collection.delete_many({})` reloads with incremental upserts driven by **Atlas Triggers** (listening to Change Streams) or scheduled cron pipelines using content hashing to re-embed only modified documents.
5. **Credential Hygiene:**
   Store secrets in `.env` (gitignored) or a secrets manager (AWS Secrets Manager / Vault) rather than committed `key_param.py` files.

---

## 8. Diagnostics & Troubleshooting Matrix

| Symptom | Likely Root Cause | Remediation |
| :--- | :--- | :--- |
| **Empty retrieval results** | Vector index still building, `numDimensions` mismatch (e.g., `1536` vs `1024`), or unindexed `pre_filter` field | Confirm index status is `READY`; align `numDimensions` to embedding model; add filter fields to index definition. |
| **Hallucinated / off-topic answers** | Permissive prompt, high `temperature`, or low-relevance chunks | Set `temperature=0`, enforce explicit refusal rules, and apply `similarity_score_threshold` or a reranker. |
| **Incomplete / cut-off answers** | `chunk_size` too small, zero overlap, or `k` too low | Increase `chunk_overlap` (15–30%), raise `k`, or adopt two-stage retrieval + reranking. |
| **Stale answers** | Source documents updated without re-embedding | Implement scheduled ingestion jobs or event-driven Atlas Triggers. |

---

## 9. Credential & Verification Summary

* **Course:** *RAG with MongoDB* — MongoDB University
* **Credential:** *Building RAG Apps Using MongoDB* (Credly Digital Badge)
* **Artifacts:**
  * Unit Notes: [`notes/unit-01-identify-rag-architecture.md`](../notes/unit-01-identify-rag-architecture.md), [`notes/unit-02-describe-chunking-strategies.md`](../notes/unit-02-describe-chunking-strategies.md), [`notes/unit-03-create-a-rag-application.md`](../notes/unit-03-create-a-rag-application.md)
  * Lab Implementation & Logs: [`lab/README.md`](../lab/README.md), [`lab/load_data.py`](../lab/load_data.py), [`lab/demo.py`](../lab/demo.py)