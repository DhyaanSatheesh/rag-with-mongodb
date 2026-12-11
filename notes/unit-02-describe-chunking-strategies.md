# Unit 2: Describe Chunking Strategies

> **Course:** RAG with MongoDB (MongoDB University)  
> **Navigation:** [← Unit 1: RAG Architecture](./unit-01-identify-rag-architecture.md) | [Repository Home](../README.md) | [Next: Unit 3 — Create a RAG Application →](./unit-03-create-a-rag-application.md)

---

## Lesson 2.1: Preparing the Data

Data ingestion in a RAG system follows a **three-step process**: **1) Identifying data sources**, **2) Preparing the data** (sanitizing, metadata tagging, chunking, and embedding), and **3) Storing the data** in MongoDB Atlas.

### 1. End-to-End Ingestion Pipeline

```mermaid
flowchart LR
    A["1. Identify Source<br/>(The Little Book of MongoDB PDF)"] --> B["Load via PyPDFLoader<br/>(Array of Pages)"]
    B --> C["2. Sanitize<br/>(Filter pages > 20 words)"]
    C --> D["3. Generate Metadata<br/>(LLM + create_metadata_tagger)"]
    D --> E["4. Chunk Data<br/>(RecursiveCharacterTextSplitter:<br/>size=500, overlap=150)"]
    E --> F["5. Generate Embeddings<br/>(Voyage AI / OpenAI)"]
    F --> G[("6. Store in Atlas<br/>(Chunks + Metadata + Vectors)")]
```

---

### 2. Step-by-Step Ingestion Breakdown

1. **Identify & Load Data Sources:**
   * Choose domain-specific sources (e.g., *The Little Book of MongoDB* in PDF format) to fill gaps in the LLM's general training data.
   * Use LangChain's `PyPDFLoader` to parse the PDF into an array of page objects, each carrying default metadata (`source`, `page`).
2. **Sanitize the Data:**
   * Remove sensitive, empty, or low-value content (such as blank cover pages) before embedding to protect accuracy and avoid unnecessary API costs.
   * *Multi-Format Tip:* When ingesting mixed formats (e.g., PDFs + HTML), converting all sources into **Markdown** simplifies programmatic parsing.
   * *Course Filter:* Keep only pages containing **more than 20 words** in `cleaned_pages`.
3. **Generate Rich Metadata (for Pre-Filtering):**
   * Atlas Vector Search supports **pre-filtering** on metadata *before* running vector similarity search, narrowing the search space and improving latency and precision.
   * Use LangChain's `create_metadata_tagger` with a generative LLM and a JSON schema to extract structured fields (`title`, `keywords`, `hasCode`) from `cleaned_pages` *before* splitting.
4. **Chunk the Data:**
   * Use `RecursiveCharacterTextSplitter` with `chunk_size=500` and `chunk_overlap=150` so each chunk focuses on a single topic (e.g., MongoDB collections) while preserving context across adjacent boundaries.
5. **Generate Embeddings & Store in Atlas:**
   * Pass `split_docs`, the embedding model, and the target PyMongo collection to `MongoDBAtlasVectorSearch.from_documents()`.
6. **Keep Data Fresh in Production:**
   * For dynamic sources, schedule an **Atlas Trigger** or **cron job** to pull updated data and re-run the sanitize $\rightarrow$ tag $\rightarrow$ chunk $\rightarrow$ embed pipeline.

---

### 3. Code Summary: Preparing the Data (`load_data.py`)

**Prerequisites:** MongoDB Atlas Connection String (`MONGODB_URI`), Voyage AI API Key (`VOYAGE_API_KEY`), OpenAI API Key (`LLM_API_KEY`).

**Install Dependencies:**
```bash
pip3 install langchain langchain_community langchain_core langchain_voyageai langchain_openai langchain_mongodb pymongo pypdf
```

**Embedding Model Highlight (`voyage-3.5-lite`):**
* **Context Length:** 32,000 tokens
* **Matryoshka Dimensions:** `1024` (default), `2048`, `512`, `256`
* **Quantization:** Supports `float`, `int8`, and `binary`

**Reference Implementation (`load_data.py`):**
```python
from pymongo import MongoClient
from langchain_openai import ChatOpenAI
from langchain_voyageai import VoyageAIEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_transformers.openai_functions import (
    create_metadata_tagger,
)
import key_param

# 1. Connect to MongoDB Atlas
client = MongoClient(key_param.MONGODB_URI)
dbName = "book_mongodb_chunks"
collectionName = "chunked_data"
collection = client[dbName][collectionName]

# 2. Load PDF & Sanitize (drop pages with <= 20 words)
loader = PyPDFLoader("./sample_files/mongodb.pdf")
pages = loader.load()
cleaned_pages = [
    page for page in pages if len(page.page_content.split(" ")) > 20
]

# 3. Configure Recursive Text Splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=150,
)

# 4. Generate Structured Metadata with an LLM
schema = {
    "properties": {
        "title": {"type": "string"},
        "keywords": {"type": "array", "items": {"type": "string"}},
        "hasCode": {"type": "boolean"},
    },
    "required": ["title", "keywords", "hasCode"],
}

llm = ChatOpenAI(
    openai_api_key=key_param.LLM_API_KEY,
    temperature=0,
    model="gpt-4o-mini",
)

document_transformer = create_metadata_tagger(metadata_schema=schema, llm=llm)
docs = document_transformer.transform_documents(cleaned_pages)

# 5. Split Enriched Pages into Chunks
split_docs = text_splitter.split_documents(docs)

# 6. Generate Embeddings & Store in Atlas
embeddings = VoyageAIEmbeddings(
    voyage_api_key=key_param.VOYAGE_API_KEY,
    model="voyage-3.5-lite",
)

vectorStore = MongoDBAtlasVectorSearch.from_documents(
    split_docs, embeddings, collection=collection
)
```

> **Security & 2026 Modernization Note:** Never commit `key_param.py`—use `.env` with `python-dotenv` and add `.env` to `.gitignore`. Import `MongoDBAtlasVectorSearch` from `langchain_mongodb` and `RecursiveCharacterTextSplitter` from `langchain_text_splitters`.

---

## Lesson 2.2: Chunking Strategies

**Chunking** occurs during the **transformation stage** of the RAG ingestion pipeline. Chunks can be raw source excerpts, LLM-generated summaries stored alongside raw code, or multimodal segments (images, video, audio).

### 1. Why Chunk? (Even with 100K+ Context Windows)

```mermaid
flowchart LR
    Source["Large Source Document<br/>(e.g., 50,000 tokens)"] --> Chunking["Chunking Strategy<br/>(e.g., 50 chunks x 1,000 tokens)"]
    Chunking --> Search["Atlas Vector Search<br/>(Retrieves top-k relevant chunks)"]
    Search --> Window["LLM Context Window<br/>(e.g., 32,000 token limit)"]
    Window --> Output["Accurate, Grounded Response"]
```

1. **Fitting Within the Context Window:** A token is roughly **4 characters**. Exceeding an LLM's context window forces it to forget earlier tokens or stop generating mid-sentence.
2. **Maximizing Accuracy, Relevancy & Precision:** Even with massive context windows, ingesting huge prompts is slow, compute-heavy, and degrades attention. Chunking helps RAG systems pass the **Needle in a Haystack test** by retrieving only focused, high-signal passages.

---

### 2. The Three Key Components of a Chunking Strategy

```mermaid
flowchart TD
    Strategy["Chunking Strategy"] --> Size["1. Chunk Size<br/>(Max tokens per chunk)"]
    Strategy --> Overlap["2. Chunk Overlap<br/>(Shared tokens across boundaries)"]
    Strategy --> Split["3. Splitting Technique<br/>(Boundary detection rule)"]
```

| Component | Definition | Practical Guidelines & Trade-offs |
| :--- | :--- | :--- |
| **1. Chunk Size** | Maximum number of tokens per chunk. | Must be well below the LLM's context window because **multiple chunks + metadata** are sent together (e.g., 200–300 tokens for a 2,048-token window). Smaller chunks increase total chunk count and storage overhead. |
| **2. Chunk Overlap** | Number of duplicate tokens shared between adjacent chunks. | Preserves context across boundaries so ideas aren't cut off mid-thought. Larger overlap = richer boundary context (with controlled duplication). Some use cases (e.g., standalone records) may not need overlap. |
| **3. Splitting Technique** | The rule determining where one chunk ends and the next begins. | Ranges from **naive** (fixed character/token count) to **recursive/structural** (paragraphs, Markdown headers) to **semantic** (embedding similarity drops or LLM-guided splitting). |

---

### Unit 2 Key Takeaways
* Data ingestion = **Identify $\rightarrow$ Prepare (Sanitize, Tag Metadata, Chunk, Embed) $\rightarrow$ Store**.
* We chunk both to **fit LLM context windows** and to **pass the needle-in-a-haystack test** with high-precision retrieval.
* There is no one-size-fits-all chunking strategy—tune **chunk size**, **chunk overlap**, and **splitting technique** experimentally and evaluate continuously.