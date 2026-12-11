# Hands-On Lab: Build a RAG Application with MongoDB Atlas

> **Course:** RAG with MongoDB (MongoDB University)  
> **Navigation:** [Repository Home](../README.md) | [Technical Whitepaper](../docs/WHITEPAPER.md) | [Unit 1 Notes](../notes/unit-01-identify-rag-architecture.md) | [Unit 2 Notes](../notes/unit-02-describe-chunking-strategies.md) | [Unit 3 Notes](../notes/unit-03-create-a-rag-application.md)

This directory contains the complete implementation, execution logs, `mongosh` verification, and engineering analysis for the **MongoDB University — Build RAG Application with MongoDB** lab. Across three progressive stages, the lab transforms a 36-page technical PDF (*The Little MongoDB Book*) into a grounded Retrieval-Augmented Generation (RAG) pipeline backed by **MongoDB Atlas Vector Search**, **Voyage AI**, **OpenAI**, and **LangChain (LCEL)**.

---

## End-to-End Lab Architecture

```mermaid
flowchart TB
    subgraph Part1 ["Part 1: Ingestion & Storage (lab/load_data.py)"]
        direction LR
        PDF["/lab/mongodb.pdf<br/>(36 Pages)"] --> LOAD["PyPDFLoader<br/>+ Sanitize (>20 words)"]
        LOAD --> META["Metadata Tagger<br/>(gpt-4o-mini:<br/>title, keywords, hasCode)"]
        META --> SPLIT["RecursiveCharacterTextSplitter<br/>(size=500, overlap=150)"]
        SPLIT --> EMB1["VoyageAIEmbeddings<br/>(voyage-3.5-lite)"]
        EMB1 --> DB[("MongoDB Atlas<br/>langchain_demo.chunked_data<br/>(170 Documents)")]
    end

    subgraph Part2 ["Part 2: Vector Retrieval (lab/demo.py)"]
        direction LR
        Q["User Query"] --> EMB2["VoyageAIEmbeddings"]
        EMB2 --> VS["MongoDBAtlasVectorSearch<br/>($vectorSearch, k=3)"]
        IDX[("Atlas Search Index<br/>(vector_index)")] -.-> VS
        DB -.-> VS
        VS --> DOCS["Top-3 Retrieved<br/>LangChain Documents"]
    end

    subgraph Part3 ["Part 3: Grounded Generation (lab/demo.py)"]
        direction LR
        DOCS --> FMT["Join Chunks ('\\n\\n')<br/>+ RunnablePassthrough()"]
        Q --> FMT
        FMT --> PR["PromptTemplate<br/>(Anti-Hallucination Rules)"]
        PR --> LLM["ChatOpenAI<br/>(temperature=0)"]
        LLM --> PARSE["StrOutputParser"]
        PARSE --> ANS["Grounded Response"]
    end
```

---

## Lab Environment & Configuration

| Component | Configuration / Value | Role |
| :--- | :--- | :--- |
| **Database & Collection** | `langchain_demo.chunked_data` | Stores text chunks, metadata, and dense vectors in a unified document model. |
| **Vector Search Index** | `vector_index` | Indexes the `embedding` vector field (`cosine` similarity) and `hasCode` filter field. |
| **Source Corpus** | `/lab/mongodb.pdf` (36 pages) | *The Little MongoDB Book* by Karl Seguin. |
| **Chunking Strategy** | `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=150`) | Splits pages into paragraph-scale chunks while preserving boundary context. |
| **Metadata Extraction LLM** | OpenAI `gpt-4o-mini` (`temperature=0`) | Extracts structured `title`, `keywords`, and `hasCode` attributes per page. |
| **Embedding Model** | Voyage AI `voyage-3.5-lite` (1024 dimensions) | Generates semantic vector representations for chunks and queries. |
| **Orchestration** | LangChain Expression Language (`LCEL`) | Declaratively pipes retrieval, prompt formatting, generation, and output parsing. |

---

## Part 1: Data Ingestion, Metadata Tagging & Vector Storage (`load_data.py`)

### Step-by-Step Implementation
1. **Connect & Reset Target Collection:** Authenticates to MongoDB Atlas via `PyMongo` using `CONNECTION_STRING` and clears prior documents in `langchain_demo.chunked_data` (`collection.delete_many({})`) so repeated lab runs remain idempotent.
2. **Load & Sanitize PDF Pages:** Parses `/lab/mongodb.pdf` (36 pages) with `PyPDFLoader` and filters out empty cover/title pages by keeping only pages with **more than 20 words** in `cleaned_pages`.
3. **LLM-Powered Metadata Tagging:** Uses `create_metadata_tagger` with `gpt-4o-mini` (`temperature=0`) and a strict JSON schema to extract `title`, `keywords`, and `hasCode` from each cleaned page prior to chunking.
4. **Recursive Chunking:** Splits the enriched pages with `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=150)`. Each resulting chunk inherits its parent page's extracted metadata alongside PDF provenance metadata.
5. **Embed & Persist in Atlas:** Calls `MongoDBAtlasVectorSearch.from_documents(split_docs, embeddings, collection=collection)` to generate embeddings and write all **170 documents** to Atlas.

### Execution & Terminal Output
```bash
python3 /lab/load_data.py
```

```text
/lab/load_data.py:4: DeprecationWarning: `langchain-community` is being sunset and is no longer actively maintained. See [https://github.com/langchain-ai/langchain-community/issues/674](https://github.com/langchain-ai/langchain-community/issues/674) for details and migration guidance toward standalone integration packages.
  from langchain_community.document_loaders import PyPDFLoader
Deleting the collection before adding new data
Splitting the documents into chunks
Creating metadata for the documents
Generating an instance of VoyageAIEmbeddings
Storing the vectors in MongoDB Atlas
Successfully stored 170 documents in MongoDB Atlas
```

### Database Verification (`mongosh`)
Inspecting the ingested collection in `mongosh` confirms that text, embeddings, LLM-extracted metadata, and PDF source metadata are stored together in a single BSON document:

```javascript
db.chunked_data.findOne()
```

```javascript
{
  _id: ObjectId('66ac02b453c5b192f3568b6e'),
  text: 'About This Book\n' +
    'License\n' +
    'The Little MongoDB Book is licensed under the Attribution-NonCommercial 3.0 Unported\n' +
    'license. Y ou should not have paid for this book.\n' +
    'You are basically free to copy, distribute, modify or display the book. However, please\n' +
    'always attribute the book to its original author - Karl Seguin - and do not use it for com-\n' +
    'mercial purposes. You can see the full text of the license at: http://creativecommons.\n' +
    'org/licenses/by-nc/3.0/legalcode\n' +
    'About The Original Author',
  embedding: [
    0.020027318969368935,
    // ... dense vector array
  ],
  title: 'The Little MongoDB Book',
  keywords: [
    'MongoDB',
    'Karl Seguin',
    'Attribution-NonCommercial 3.0 Unported',
    'Asya Kamsky',
    '6.0'
  ],
  hasCode: true,
  producer: 'xdvipdfmx (20190503)',
  creator: 'LaTeX with hyperref',
  creationdate: '2022-05-27T16:48:41-04:00',
  source: '/lab/mongodb.pdf',
  total_pages: 36,
  page: 1,
  page_label: '1'
}
```

### Stored Document Schema Breakdown

| Schema Layer | Fields | Purpose in the RAG Pipeline |
| :--- | :--- | :--- |
| **Core Content** | `_id`, `text` | Raw text passage injected into the LLM prompt as context. |
| **Vector Representation** | `embedding` | Dense floating-point vector queried by `$vectorSearch`. |
| **LLM-Extracted Metadata** | `title`, `keywords`, `hasCode` | Structured fields enabling Atlas Vector Search pre-filtering. |
| **Source Provenance** | `source`, `page`, `page_label`, `total_pages`, `creator`, `producer`, `creationdate` | Page-level traceability and citation support. |

---

## Part 2: Atlas Vector Search Retriever (`demo.py`)

### Atlas Vector Search Index (`vector_index`)
Before querying, the `vector_index` definition is configured on `langchain_demo.chunked_data`:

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

### Step-by-Step Retriever Setup
1. **Connect to the Existing Vector Store:** Calls `MongoDBAtlasVectorSearch.from_connection_string()` with `connection_string`, namespace `"langchain_demo.chunked_data"`, `VoyageAIEmbeddings`, and `index_name="vector_index"`.
2. **Configure Top-$k$ Similarity Search:** Calls `vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 3})` and invokes `.invoke(query)` to return the top 3 matching `Document` objects.

### Sample Retrieved `Document` Output
```python
[
    Document(
        metadata={
            '_id': '68bee58bc2dfb17fdc2461bc',
            'title': 'MongoDB Features and Capabilities',
            'keywords': [
                'capped collections',
                'TTL Indexes',
                'durability',
                'journaling',
                'full text search',
                'transactions',
                'ACID transactions',
                'atomic update operations',
            ],
            'hasCode': False,
            'source': '/lab/mongodb.pdf',
            'producer': 'xdvipdfmx (20190503)',
            'creator': 'LaTeX with hyperref',
            'creationdate': '2022-05-27T16:48:41-04:00',
            'total_pages': 36,
            'page_label': '31',
            'page': 31,
        },
        page_content=(
            'engine. With MongoDB’s support for arrays and full text search, '
            'you will only need to look to other solutions if you need a more '
            'powerful and full-featured full text search engine.\n'
            'Transactions\n'
            'MongoDB added full support for ACID transactions in 4.0 '
            '(extending it to sharded clusters in 4.2)...'
        ),
    )
]
```

---

## Part 3: Grounded Answer Generation with LCEL (`demo.py`)

### Step-by-Step Chain Assembly
1. **Grounded Prompt Template:** Uses `PromptTemplate.from_template()` (from `langchain_core.prompts`) with explicit anti-hallucination constraints—instructing the LLM to answer strictly from `{context}`, refuse if context is missing or unrelated, and restrict recommendations to MongoDB.
2. **Parallel Input Formatting (`retrieve`):** Maps `"context"` to `retriever | (lambda docs: "\n\n".join([d.page_content for d in docs]))` and `"question"` to `RunnablePassthrough()`.
3. **Deterministic Generation & Parsing:** Configures `ChatOpenAI(temperature=0)` and `StrOutputParser()`.
4. **LCEL Pipeline Execution:** Chains all stages declaratively via the pipe operator (`|`):
   ```python
   rag_chain = retrieve | custom_rag_prompt | llm | response_parser
   answer = rag_chain.invoke(query)
   ```

### Execution & Verification Output
```bash
python3 /lab/demo.py
```

```text
Running query: When did MongoDB begin supporting multi-document transactions?
Response: MongoDB began supporting multi-document transactions in version 4.0, which was released in June 2018
=========================================================
Running query: Why is the sky blue?
Response: I don't know.
```

### Verification Summary

| Test Case | Input Query | Observed Response | Validation Result |
| :--- | :--- | :--- | :--- |
| **Test 1 (In-Domain)** | *"When did MongoDB begin supporting multi-document transactions?"* | Accurately cites MongoDB version 4.0 (June 2018) from retrieved page 31 context. | Confirms end-to-end vector retrieval + grounded synthesis. |
| **Test 2 (Out-of-Domain)** | *"Why is the sky blue?"* | *"I don't know."* | Confirms prompt guardrails and `temperature=0` mitigate hallucinations. |

---

## Engineering Observations & Production Hardening

1. **Embedding Model & Dimension Parity:** In the lab instructions, Part 1/Part 2 used `voyage-3.5-lite` (1024 dimensions), whereas the Part 3 starter snippet referenced `voyage-context-3` and the Part 1 template initially contained a placeholder string `model="VoyageAIEmbeddings"`. Those variations worked inside the mocked lab sandbox, but live deployments require **identical embedding models and dimensions** across ingestion, index definition, and query-time retrieval so vectors reside in the same semantic space. Both scripts in this folder standardize on `voyage-3.5-lite` (configurable via environment variables).
2. **Sunsetting of `langchain-community`:** The terminal warning during `load_data.py` execution highlights that `langchain-community` is deprecated in favor of standalone integration packages (`langchain-mongodb`, `langchain-voyageai`, `langchain-openai`, `langchain-text-splitters`, and `langchain-core`).
3. **Incremental Ingestion vs. Full Collection Drops:** `load_data.py` runs `collection.delete_many({})` for a clean lab baseline. In production workloads, replace destructive full reloads with incremental upserts triggered by content hashes or **MongoDB Atlas Triggers**.