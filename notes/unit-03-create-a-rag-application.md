# Unit 3: Create a RAG Application

> **Course:** RAG with MongoDB (MongoDB University)  
> **Navigation:** [← Unit 2: Chunking Strategies](./unit-02-describe-chunking-strategies.md) | [Repository Home](../README.md) | [Hands-On Lab →](../lab/README.md)

---

## Lesson 3.1: Retrieving the Data

Once chunks and embeddings are stored in MongoDB Atlas, the **retriever** vectorizes the user's query (using the **exact same embedding model** used during ingestion) and runs **Atlas Vector Search** (`$vectorSearch`) to find the most relevant chunks.

### 1. Retrieval Pipeline Overview

```mermaid
flowchart LR
    Query["User Query<br/>(Natural Language)"] --> Embed["Embedding Model<br/>(MUST match ingestion model)"]
    Embed --> VS["MongoDBAtlasVectorSearch<br/>($vectorSearch)"]
    Index[("Atlas Vector Search Index<br/>(vector + filter fields)")] -.->|"Pre-filter (e.g., hasCode)"| VS
    VS --> Score["Optional Score Filtering<br/>(similarity_score_threshold)"]
    Score --> Results["Top-k Relevant Chunks<br/>(+ Metadata)"]
```

---

### 2. Atlas Vector Search Index Definition (`vector_index`)

Create this index on the `chunked_data` collection in the Atlas UI before querying:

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

> **⚠️ Dimension Gotcha:** `numDimensions` must match your embedding model's exact output (`1024` is the default for `voyage-3.5-lite`; `1536` was used for legacy OpenAI models). Any metadata field used in `pre_filter` (such as `hasCode`) **must** be explicitly indexed with `"type": "filter"`.

---

### 3. Tuning Retrieval Parameters

| Parameter | Options / Example | Purpose & Behavior |
| :--- | :--- | :--- |
| **`search_type`** | `"similarity"`, `"similarity_score_threshold"`, `"mmr"` | Controls ranking and score-based filtering. |
| **`k`** | `3` | Maximum number of top matching chunks to return. |
| **`pre_filter`** | `{"hasCode": {"$eq": False}}` | Filters documents *before* vector search runs, reducing vectors scanned and improving latency. |
| **`score_threshold`** | `0.01` (requires `search_type="similarity_score_threshold"`) | Drops results below the threshold. LangChain normalizes scores lower than raw Atlas scores, so tune thresholds experimentally. |

---

### 4. Code Summary: Retrieving the Data (`rag.py`)

```python
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_voyageai import VoyageAIEmbeddings
import key_param

dbName = "book_mongodb_chunks"
collectionName = "chunked_data"
index = "vector_index"

vectorStore = MongoDBAtlasVectorSearch.from_connection_string(
    key_param.MONGODB_URI,
    f"{dbName}.{collectionName}",
    VoyageAIEmbeddings(
        voyage_api_key=key_param.VOYAGE_API_KEY,
        model="voyage-3.5-lite",
    ),
    index_name=index,
)

def query_data(query: str):
    retriever = vectorStore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={
            "k": 3,
            "pre_filter": {"hasCode": {"$eq": False}},
            "score_threshold": 0.01,
        },
    )
    results = retriever.invoke(query)
    print(results)

query_data("When did MongoDB begin supporting multi-document transactions?")
```

---

## Lesson 3.2: Answer Generation

The **generator** takes the retrieved chunks and the user's question, formats them into a grounded prompt, and invokes a **generative LLM** (separate from the embedding model) to produce a natural-language answer.

### 1. Generator & LCEL Chain Architecture

```mermaid
flowchart LR
    Query["User Query"] --> Retrieve
    subgraph Retrieve ["1. Retrieve Dictionary"]
        direction TB
        C["context: retriever | join('\\n\\n')"]
        Q["question: RunnablePassthrough()"]
    end
    Retrieve -->|"|"| Prompt["2. PromptTemplate<br/>(Guardrails + {context} + {question})"]
    Prompt -->|"|"| LLM["3. ChatOpenAI<br/>(temperature=0)"]
    LLM -->|"|"| Parser["4. StrOutputParser<br/>(Clean String Output)"]
    Parser --> Answer["Grounded Answer"]
```

---

### 2. Core Generator Components

| Component | LangChain Class / Pattern | Role in the Chain |
| :--- | :--- | :--- |
| **Prompt Template** | `PromptTemplate.from_template()` | Sets anti-hallucination rules (refuse when context is missing/unrelated, stay within MongoDB domain) and defines `{context}` and `{question}` placeholders. |
| **Context Formatter** | `retriever \| (lambda docs: "\n\n".join(...))` | Joins the list of retrieved `Document` chunks into a single multi-paragraph string. |
| **Query Forwarding** | `RunnablePassthrough()` | Passes the original user query unchanged into `{question}`. |
| **Generative Model** | `ChatOpenAI(temperature=0)` | Synthesizes a deterministic, grounded answer from the prompt. |
| **Output Parser** | `StrOutputParser()` | Extracts a clean plain-text string from the LLM response object. |

---

### 3. Code Summary: Complete End-to-End RAG Application (`rag.py`)

```python
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_openai import ChatOpenAI
from langchain_voyageai import VoyageAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
import key_param

dbName = "book_mongodb_chunks"
collectionName = "chunked_data"
index = "vector_index"

# 1. Initialize Atlas Vector Store
vectorStore = MongoDBAtlasVectorSearch.from_connection_string(
    key_param.MONGODB_URI,
    f"{dbName}.{collectionName}",
    VoyageAIEmbeddings(
        voyage_api_key=key_param.VOYAGE_API_KEY,
        model="voyage-3.5-lite",
    ),
    index_name=index,
)

def query_data(query: str) -> str:
    # 2. Configure Retriever
    retriever = vectorStore.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 3,
            "pre_filter": {"hasCode": {"$eq": False}},
        },
    )

    # 3. Define Grounded Prompt Template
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

    # 4. Prepare Chain Inputs
    retrieve = {
        "context": retriever | (lambda docs: "\n\n".join([d.page_content for d in docs])),
        "question": RunnablePassthrough(),
    }

    # 5. Initialize LLM & Parser
    llm = ChatOpenAI(openai_api_key=key_param.LLM_API_KEY, temperature=0)
    response_parser = StrOutputParser()

    # 6. Assemble & Invoke LCEL Chain
    rag_chain = (
        retrieve
        | custom_rag_prompt
        | llm
        | response_parser
    )

    return rag_chain.invoke(query)

# In-domain test
print(query_data("When did MongoDB begin supporting multi-document transactions?"))

# Out-of-domain guardrail test
print(query_data("Why is the sky blue?"))
```

---

### 4. Verification: In-Domain vs. Out-of-Domain Testing

| Test Query | Expected Behavior | Verified Outcome |
| :--- | :--- | :--- |
| *"When did MongoDB begin supporting multi-document transactions?"* | Answer accurately from retrieved chunks. | Cites MongoDB 4.0 (released June 2018). |
| *"Why is the sky blue?"* | Refuse / state it does not know. | Returns `"I don't know."` (confirming prompt guardrails prevent hallucination). |

---

### Unit 3 Key Takeaways
* **Atlas Vector Search** serves as the RAG retriever, supporting top-$k$ similarity search, indexed metadata **pre-filtering**, and normalized **score thresholds**.
* **LCEL (`|`)** declaratively chains retrieval, prompt formatting, LLM generation, and output parsing into a single runnable pipeline.
* Always test both **in-domain** and **out-of-domain** queries to verify groundedness and anti-hallucination guardrails.