"""
Parts 2 & 3: Atlas Vector Search Retrieval & Grounded Answer Generation (LCEL)
MongoDB University — RAG with MongoDB Lab

Connects to an existing MongoDB Atlas Vector Search index, retrieves top-k
semantically relevant chunks, and synthesizes grounded responses using a
LangChain Expression Language (LCEL) pipeline.
"""

import os
from typing import List
from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_mongodb import MongoDBAtlasVectorSearch
from langchain_openai import ChatOpenAI
from langchain_voyageai import VoyageAIEmbeddings

# Load local .env first, falling back to the MongoDB University lab container path
load_dotenv()
if os.path.exists("/app/.env"):
    load_dotenv("/app/.env")

# Database, index & model configuration (standardized with load_data.py)
CONNECTION_STRING = os.getenv("CONNECTION_STRING") or os.getenv("MONGODB_URI")
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "mock_voyageai_key")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "mock_openai_key")

DB_NAME = os.getenv("MONGODB_DB_NAME", "langchain_demo")
COLLECTION_NAME = os.getenv("MONGODB_COLLECTION_NAME", "chunked_data")
INDEX_NAME = os.getenv("MONGODB_VECTOR_INDEX", "vector_index")

VOYAGEAI_MODEL = os.getenv("VOYAGE_MODEL", "voyage-3.5-lite")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")


def get_vector_store() -> MongoDBAtlasVectorSearch:
    """Initialize MongoDBAtlasVectorSearch against the target Atlas collection."""
    if not CONNECTION_STRING:
        raise ValueError(
            "Missing CONNECTION_STRING (or MONGODB_URI) in environment variables."
        )

    embeddings = VoyageAIEmbeddings(
        model=VOYAGEAI_MODEL,
        voyage_api_key=VOYAGE_API_KEY,
    )

    return MongoDBAtlasVectorSearch.from_connection_string(
        connection_string=CONNECTION_STRING,
        namespace=f"{DB_NAME}.{COLLECTION_NAME}",
        embedding=embeddings,
        index_name=INDEX_NAME,
    )


def retrieve_documents(query: str, k: int = 3) -> List[Document]:
    """Part 2: Retrieve the top-k semantically similar chunks from Atlas."""
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )
    return retriever.invoke(query)


def query_data(query: str) -> str:
    """Part 3: Retrieve context from Atlas and generate a grounded answer via LCEL."""
    vector_store = get_vector_store()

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
        "context": retriever
        | (lambda docs: "\n\n".join([d.page_content for d in docs])),
        "question": RunnablePassthrough(),
    }

    llm = ChatOpenAI(
        openai_api_key=OPENAI_API_KEY,
        temperature=0,
        model=OPENAI_MODEL,
    )

    response_parser = StrOutputParser()

    rag_chain = retrieve | custom_rag_prompt | llm | response_parser

    answer = rag_chain.invoke(query)
    print(answer)
    return answer


if __name__ == "__main__":
    # Test 1: In-domain query (grounded in The Little MongoDB Book)
    in_domain_question = (
        "When did MongoDB begin supporting multi-document transactions?"
    )
    print(f"Running query: {in_domain_question}")
    query_data(in_domain_question)

    print("=========================================================")

    # Test 2: Out-of-domain query (verifies anti-hallucination guardrails)
    out_of_domain_question = "Why is the sky blue?"
    print(f"Running query: {out_of_domain_question}")
    query_data(out_of_domain_question)