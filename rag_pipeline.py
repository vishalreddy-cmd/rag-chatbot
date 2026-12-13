"""Shared retrieval pipeline used by both app.py and ragas_eval.py.

Three retrieval modes:
  dense          FAISS vector search over all-MiniLM-L6-v2 embeddings (the original app)
  hybrid         BM25 keyword search + FAISS vector search, merged with
                 reciprocal rank fusion (RRF)
  hybrid_rerank  hybrid, then the fused candidates are re-scored by a
                 cross-encoder reranker and the best TOP_K are kept
"""
import re
from typing import Any, List, Optional

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ConfigDict
from rank_bm25 import BM25Okapi

DOC_PATH = "data/your_document.txt"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 3          # chunks handed to the LLM
CANDIDATES = 10    # results each retriever contributes before fusion
RRF_K = 60         # standard RRF constant
MODES = ("dense", "hybrid", "hybrid_rerank")


def load_chunks(path: str = DOC_PATH) -> List[Document]:
    docs = TextLoader(path, encoding="utf-8").load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks


def default_embeddings():
    from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def default_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL)


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def format_docs(docs: List[Document]) -> str:
    return "\n\n".join(d.page_content for d in docs)


class HybridRetriever(BaseRetriever):
    """BM25 + vector search fused with RRF, optionally reranked by a cross-encoder."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    chunks: List[Document]
    vectorstore: Any
    bm25: Any
    reranker: Optional[Any] = None
    k: int = TOP_K
    candidates: int = CANDIDATES
    rrf_k: int = RRF_K

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> List[Document]:
        # 1. Semantic search: good at paraphrases ("employer" vs "works at")
        dense_ids = [d.metadata["chunk_id"]
                     for d in self.vectorstore.similarity_search(query, k=self.candidates)]

        # 2. Keyword search: good at exact names, numbers and acronyms (RFM, AUC, 2K Games)
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        bm25_ids = [i for i in ranked if scores[i] > 0][: self.candidates]

        # 3. Reciprocal rank fusion: score = sum of 1 / (rrf_k + rank) across both lists
        fused = {}
        for ranking in (dense_ids, bm25_ids):
            for rank, cid in enumerate(ranking, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
        pool = sorted(fused, key=fused.get, reverse=True)

        # 4. Cross-encoder rerank: reads query and chunk together for a sharper relevance score
        if self.reranker is not None and pool:
            ce_scores = self.reranker.predict([(query, self.chunks[i].page_content) for i in pool])
            pool = [cid for _, cid in sorted(zip(ce_scores, pool), key=lambda x: x[0], reverse=True)]

        return [self.chunks[i] for i in pool[: self.k]]


def build_retriever(mode: str, chunks: List[Document], vectorstore, reranker=None, k: int = TOP_K):
    if mode == "dense":
        return vectorstore.as_retriever(search_kwargs={"k": k})
    bm25 = BM25Okapi([tokenize(c.page_content) for c in chunks])
    if mode == "hybrid":
        return HybridRetriever(chunks=chunks, vectorstore=vectorstore, bm25=bm25, k=k)
    if mode == "hybrid_rerank":
        return HybridRetriever(chunks=chunks, vectorstore=vectorstore, bm25=bm25,
                               reranker=reranker or default_reranker(), k=k)
    raise ValueError(f"Unknown mode {mode!r}, expected one of {MODES}")


def build_vectorstore(chunks: List[Document], embeddings=None):
    return FAISS.from_documents(chunks, embeddings or default_embeddings())
