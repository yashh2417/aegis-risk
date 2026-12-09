import json
from typing import List

from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

try:
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    from langchain_classic.retrievers import EnsembleRetriever

from aegis_risk.config import settings


class PolicyRAG:
    """Hybrid Policy Retriever built with LangChain (FAISS + BM25 EnsembleRetriever)."""

    def __init__(self) -> None:
        chunks_path = settings.artifacts_dir / "nb05_policy_rag" / "policy_chunks.json"
        raw_chunks = json.loads(chunks_path.read_text())

        docs = [
            Document(
                page_content=item["text"],
                metadata={"id": item["id"], "source": item["source"]},
            )
            for item in raw_chunks
        ]

        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(docs, embeddings)

        dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 2})
        bm25_retriever = BM25Retriever.from_documents(docs, k=2)

        self.retriever = EnsembleRetriever(
            retrievers=[dense_retriever, bm25_retriever],
            weights=[0.6, 0.4],
        )

    def retrieve(self, query: str, top_k: int = 2) -> List[str]:
        docs = self.retriever.invoke(query)[:top_k]
        return [f"[{doc.metadata['id']}] {doc.page_content}" for doc in docs]
