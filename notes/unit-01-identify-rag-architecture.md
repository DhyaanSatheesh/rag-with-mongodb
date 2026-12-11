# Unit 1: Identify RAG Architecture

> **Course:** RAG with MongoDB (MongoDB University)  
> **Navigation:** [Repository Home](../README.md) | [Next: Unit 2 — Chunking Strategies →](./unit-02-describe-chunking-strategies.md)

---

## Lesson 1.1: What is RAG?

### 1. The Core Problem: Why LLMs Hallucinate
Large Language Models (LLMs) like GPT or Claude are trained on massive, diverse public datasets. However, relying on an LLM alone is akin to viewing a **pixelated image of the entire internet**: you can see the broad outlines, but the specifics blur as you zoom in. When an LLM lacks exact facts, it produces **hallucinations**—confident, plausible-sounding, but factually incorrect responses.

| LLM Limitation | Root Cause | How RAG Solves It |
| :--- | :--- | :--- |
| **Insufficient / Private Data** | Models are trained on public data and have no visibility into proprietary enterprise documents, internal wikis, or private records. | Injects internal/proprietary data directly into the prompt as grounded context. |
| **Stale Data** | Models are not updated in real time; parametric knowledge stops at a fixed training cutoff date. | Feeds current, up-to-date data at query time without waiting for model retraining. |
| **Context Window / Token Limit** | Prompts have a finite **context window** (token limit). Reaching the limit causes the model to forget earlier tokens to make room for new ones, degrading output quality. | Uses tokens efficiently by retrieving and passing *only* the most relevant context needed to answer the query. |

---

### 2. What is Retrieval-Augmented Generation (RAG)?
**RAG** extends an LLM's knowledge using external data. Rather than relying on a single model, RAG pairs **two distinct model types**:
1. **Embedding Model:** Converts text chunks and user queries into dense numerical vectors so semantic similarity can be computed.
2. **Generative Model:** Takes the user's query alongside the retrieved natural-language context and synthesizes a grounded answer.

---

### 3. End-to-End RAG Architecture with MongoDB Atlas

```mermaid
flowchart TB
    subgraph Ingestion ["1. Data Ingestion Pipeline"]
        direction LR
        A["Raw Data<br/>(PDFs, Media, MongoDB Docs, Tabular)"] --> B["Sanitize & Split<br/>into Chunks"]
        B --> C["Embedding Model"]
        C --> D[("MongoDB Atlas Cluster<br/>(Chunks + Embeddings)")]
    end

    subgraph Query ["2. Retrieval & Generation Pipeline"]
        direction LR
        E["User Query"] --> F["Embedding Model<br/>(Vectorize Query)"]
        F --> G["Atlas Vector Search"]
        D -.->|"Retrieve Relevant Chunks"| G
        G --> H["Assemble Prompt<br/>(User Query + Retrieved Chunks)"]
        H --> I["Generative Model<br/>(LLM)"]
        I --> J["Grounded Response"]
    end
```

#### Step-by-Step Execution Flow
* **Data Preparation & Storage:**
  1. **Identify** relevant context sources (PDFs, media, MongoDB documents, tabular data, etc.).
  2. **Sanitize and chunk** the source data into smaller, searchable segments.
  3. **Generate embeddings** for each chunk using an embedding model.
  4. **Store** both the text chunks and their vector embeddings in a **MongoDB Atlas cluster**.
* **Query & Answer Generation:**
  1. **Vectorize** the user's question using the embedding model.
  2. **Search** via **Atlas Vector Search** to locate the most semantically relevant chunks.
  3. **Construct the prompt** by combining the user's query with the retrieved chunks as natural-language context.
  4. **Generate** the final response by sending the augmented prompt to the **generative model** (a separate model from the embedding model).

---

## Lesson 1.2: AI Integrations and Frameworks

Building a RAG system requires integrating storage, vector search, embedding models, and generative models. Because **MongoDB Atlas Vector Search** is highly extensible, developers can choose from three implementation tiers.

### 1. Three Implementation Tiers

```mermaid
flowchart TB
    Root["RAG with MongoDB Atlas Vector Search"] --> Managed["1. Fully Managed Service<br/>(e.g., Amazon Bedrock)"]
    Root --> Frameworks["2. AI Frameworks<br/>(LangChain, LlamaIndex, Semantic Kernel)"]
    Root --> Custom["3. Home-Grown / Custom<br/>(Direct SDKs & PyMongo)"]

    Managed --> M1["S3 Bucket -> Bedrock Knowledge Base<br/>(Auto-chunking & embedding) -> Atlas -> Bedrock Agent"]
    Frameworks --> F1["Pre-built abstractions & chains<br/>(Course Stack: LangChain + LCEL)"]
    Custom --> C1["Full control over ingestion,<br/>$vectorSearch pipelines, and LLM calls"]
```

| Approach | Examples | How It Works | Best For |
| :--- | :--- | :--- | :--- |
| **Fully Managed Service** | **Amazon Bedrock** | Point Bedrock at a data source (e.g., an S3 bucket of PDFs). Bedrock handles chunking, embedding, and storing vectors in Atlas as a **Knowledge Base**, which a **Bedrock Agent** queries to perform tasks. | Skipping infrastructure setup while maintaining enterprise security and privacy. |
| **AI Frameworks** | **LangChain**, **LlamaIndex**, **Microsoft Semantic Kernel** | Provides a bundled toolkit (similar to React for frontend or Express for backend) to connect retrievers, prompts, and LLMs. | Rapid, flexible development using standardized patterns. |
| **Home-Grown Solution** | Custom Python / Node.js + PyMongo | Build ingestion, `$vectorSearch` aggregation pipelines, and LLM API calls from scratch. | Maximum architectural control and minimal third-party abstraction. |

---

### 2. Why LangChain & LCEL?
This course uses **LangChain** (Python) to assemble the RAG application:
* **Chains:** Connect RAG stages (retriever, prompt template, LLM, output parser) into a sequential pipeline—conceptually similar to **MongoDB Aggregation Pipelines**, where each stage transforms data step by step.
* **LCEL (LangChain Expression Language):** A declarative pipe syntax (`|`) for composing chains cleanly into a single runnable unit.

---

### 3. Project Environment Setup

Install the course dependencies via `pip3`:

```bash
pip3 install langchain langchain_community langchain_core langchain_openai langchain_mongodb pymongo pypdf
```

| Package | Role in the RAG Pipeline |
| :--- | :--- |
| `langchain`, `langchain_core`, `langchain_community` | Core LangChain abstractions, LCEL runnables, and community integrations. |
| `langchain_openai` | Connects to OpenAI generative and embedding models. |
| `langchain_mongodb` & `pymongo` | Connects to MongoDB Atlas as the document store and Vector Search backend. |
| `pypdf` | Loads and parses PDF documents for ingestion. |

> **2026 Ecosystem Note:** `langchain-mongodb` and `langchain-voyageai` are the actively maintained standalone integration packages. `langchain-community` is being sunset, so prefer standalone packages in production environments.

---

### Unit 1 Key Takeaways
* LLMs hallucinate due to **private/insufficient data**, **stale training cutoffs**, and **overloaded context windows (token limits)**.
* RAG solves these issues by pairing an **embedding model + Atlas Vector Search** (retrieval) with a **generative model** (answer synthesis).
* Atlas Vector Search supports managed services (**Amazon Bedrock**), frameworks (**LangChain**, **LlamaIndex**, **Semantic Kernel**), or custom builds.