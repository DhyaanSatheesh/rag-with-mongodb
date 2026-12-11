"""
Part 1: Data Ingestion, Metadata Tagging, Chunking & Vector Storage
MongoDB University — RAG with MongoDB Lab

Loads a PDF document, filters low-content pages, extracts structured metadata
with an LLM, splits text into overlapping chunks, generates embeddings via
Voyage AI, and stores the resulting documents in MongoDB Atlas.
"""

import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_transformers.openai_functions import (
    create_metadata_tagger,
)
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_voyageai import VoyageAIEmbeddings
from pymongo import MongoClient

# Load local .env first, falling back to the MongoDB University lab container path
load_dotenv()
if os.path.exists("/app/.env"):
    load_dotenv("/app/.env")

# Model & environment configuration (falls back to lab sandbox defaults)
CONNECTION_STRING = os.getenv("CONNECTION_STRING") or os.getenv("MONGODB_URI")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "mock_voyageai_key")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "mock_openai_key")

DB_NAME = os.getenv("MONGODB_DB_NAME", "langchain_demo")
COLLECTION_NAME = os.getenv("MONGODB_COLLECTION_NAME", "chunked_data")

VOYAGEAI_MODEL = os.getenv("VOYAGE_MODEL", "voyage-3.5-lite")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def resolve_pdf_path() -> str:
    """Locate mongodb.pdf across lab container and local repository paths."""
    candidates = [
        Path("/lab/mongodb.pdf"),
        Path(__file__).resolve().parent / "mongodb.pdf",
        Path(__file__).resolve().parent.parent / "sample_files" / "mongodb.pdf",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return "/lab/mongodb.pdf"


def ingest_data() -> None:
    if not CONNECTION_STRING:
        raise ValueError(
            "Missing CONNECTION_STRING (or MONGODB_URI) in environment variables."
        )

    client = MongoClient(CONNECTION_STRING)
    try:
        collection = client[DB_NAME][COLLECTION_NAME]

        # 1. Reset collection for an idempotent ingestion run
        print("Deleting the collection before adding new data")
        collection.delete_many({})

        # 2. Load PDF & sanitize (filter out cover/empty pages with <= 20 words)
        pdf_path = resolve_pdf_path()
        loader = PyPDFLoader(pdf_path)
        pages = loader.load()
        cleaned_pages = [
            page for page in pages if len(page.page_content.split(" ")) > 20
        ]

        # 3. Configure recursive paragraph-level text splitter
        print("Splitting the documents into chunks")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=150,
        )

        # 4. Extract structured metadata per page using an LLM
        schema = {
            "properties": {
                "title": {"type": "string"},
                "keywords": {"type": "array", "items": {"type": "string"}},
                "hasCode": {"type": "boolean"},
            },
            "required": ["title", "keywords", "hasCode"],
        }

        print("Creating metadata for the documents")
        llm = ChatOpenAI(
            openai_api_key=OPENAI_API_KEY,
            temperature=0,
            model=OPENAI_MODEL,
        )
        document_transformer = create_metadata_tagger(
            metadata_schema=schema,
            llm=llm,
        )
        docs = document_transformer.transform_documents(cleaned_pages)

        # 5. Split metadata-enriched pages into overlapping chunks
        split_docs = text_splitter.split_documents(docs)

        # 6. Generate vector embeddings and persist chunks in MongoDB Atlas
        print("Generating an instance of VoyageAIEmbeddings")
        embeddings = VoyageAIEmbeddings(
            model=VOYAGEAI_MODEL,
            voyage_api_key=VOYAGE_API_KEY,
        )

        print("Storing the vectors in MongoDB Atlas")
        MongoDBAtlasVectorSearch.from_documents(
            split_docs,
            embeddings,
            collection=collection,
        )

        document_count = collection.count_documents({})
        print(f"Successfully stored {document_count} documents in MongoDB Atlas")
    finally:
        client.close()


if __name__ == "__main__":
    ingest_data()