import os
from dotenv import load_dotenv
from langchain_classic.retrievers import EnsembleRetriever
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()


def load_all_documents(
    chroma_dir: str | None = None,
    collection_name: str | None = None,
    embedding_model_name: str | None = None,
) -> tuple[Chroma, list[Document]]:
    """Load the persisted Chroma vector store and reconstruct LangChain Documents."""
    persist_dir = chroma_dir or os.getenv("CHROMA_DIR", "data/chroma")
    col_name = collection_name or os.getenv("CHROMA_COLLECTION", "knowledge_chunks")
    emb_model = embedding_model_name or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    embeddings = HuggingFaceEmbeddings(model_name=emb_model)
    vectorstore = Chroma(
        collection_name=col_name,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )

    raw = vectorstore.get(include=["documents", "metadatas"])
    texts = raw.get("documents") or []
    metadatas = raw.get("metadatas") or []

    docs: list[Document] = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(texts, metadatas)
        if text
    ]
    return vectorstore, docs


def build_hybrid_retriever(
    top_k: int = 6,
    dense_weight: float = 0.6,
    bm25_weight: float = 0.4,
) -> EnsembleRetriever:
    """Create a hybrid retriever combining Chroma dense search and BM25."""
    vectorstore, docs = load_all_documents()
    if not docs:
        raise ValueError("No documents found in ChromaDB. Run ingest.py first.")

    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    bm25_retriever = BM25Retriever.from_documents(docs)
    bm25_retriever.k = top_k

    return EnsembleRetriever(
        retrievers=[dense_retriever, bm25_retriever],
        weights=[dense_weight, bm25_weight],
    )


if __name__ == "__main__":
    retriever = build_hybrid_retriever(top_k=5)
    sample_query = "literacy rate by province urban rural"
    results = retriever.invoke(sample_query)
    print(f"Retrieved {len(results)} chunks for: {sample_query!r}")
    for i, doc in enumerate(results[:4], start=1):
        meta = doc.metadata
        print(
            f"[{i}] page={meta.get('page')} | type={meta.get('chunk_type')} | "
            f"chapter={meta.get('chapter')}"
        )
        print("   ", doc.page_content[:160].replace("\n", " "), "...\n")