"""
retrieval_agent.py — Retrieve relevant chunks, then ask Groq for an answer.

HOW THE RAG ANSWER IS BUILT
────────────────────────────
1. RETRIEVE  — Embed the user's question and find the closest chunks
               in Qdrant (semantic search).
2. CONTEXT   — Format those chunks into a block of text the LLM can read.
3. GENERATE  — Send the system prompt + context + question to the Groq
               LLM and get back a grounded answer.
4. PACKAGE   — Return the answer, citations, and raw chunks to the caller.

CONFIGURATION
─────────────
  GROQ_API_KEY  — Your Groq API key (set in .env).
  GROQ_MODEL    — Which model to use (default: llama-3.3-70b-versatile).
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from config import DEFAULT_CONFIG, RetrievalConfig
from RETRIVAL.hybrid import get_hybrid_retriever
from RETRIVAL.qdrantstore import QdrantVectorStore

logger = logging.getLogger(__name__)


class RetrievalAgent:
    """Three-stage RAG agent: retrieve → build context → generate answer."""

    # ── Initialisation ──────────────────────────────────────────

    def __init__(self, config: RetrievalConfig) -> None:
        """Create the Groq LLM client.

        Args:
            config: Must include a valid groq_api_key and groq_model.

        Raises:
            ValueError:  If GROQ_API_KEY is not set.
            ImportError:  If langchain-groq is not installed.
        """
        if not config.groq_api_key:
            raise ValueError("Set GROQ_API_KEY in the backend .env file.")

        try:
            from langchain_groq import ChatGroq
        except ImportError as error:
            raise ImportError(
                "The 'langchain-groq' package is required.\n"
                "Install it with:  pip install langchain-groq"
            ) from error

        self.config = config
        self.llm = ChatGroq(
            model=config.groq_model,
            groq_api_key=config.groq_api_key,
            temperature=0.1,
        )

        logger.info("Groq model initialised: %s", config.groq_model)

    def preload(self) -> None:
        """No-op — the LLM client is ready after __init__."""
        logger.info("Groq model '%s' is ready.", self.config.groq_model)

    # ── Stage 1: Retrieve ───────────────────────────────────────

    def retrieve_documents(
        self,
        query: str,
        store: QdrantVectorStore,
        metadata_filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Run hybrid search and rerank the relevant chunks.

        Args:
            query:            The user's question.
            store:            The Qdrant vector store to search.
            metadata_filters: Optional filters to narrow the search.

        Returns:
            A de-duplicated list of chunk dicts.
        """
        return get_hybrid_retriever(store, self.config).retrieve(
            query,
            metadata_filters=metadata_filters,
        )

    # ── Stage 2 + 3: Build context and generate answer ──────────

    def answer(
        self,
        question: str,
        store: QdrantVectorStore,
        metadata_filters: dict[str, Any] | None = None,
        conversation_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Full RAG pipeline: retrieve → context → generate → package.

        Args:
            question:             The user's question.
            store:                Qdrant vector store.
            metadata_filters:     Optional search filters.
            conversation_context: Optional dict with 'summary' and
                                  'recent_messages' for multi-turn chat.

        Returns:
            A dict with: answer, citations, retrieved (bool),
            retrieved_chunks (list).
        """
        logger.info("Retrieving answer context.")
        chunks = self.retrieve_documents(
            question, store=store, metadata_filters=metadata_filters,
        )

        # ── Build the document context block ────────────────
        logger.info("Building answer context from %d chunks.", len(chunks))
        retrieved_context = self._format_context(chunks)

        # ── Assemble the LLM message list ───────────────────
        messages: list[SystemMessage | HumanMessage | AIMessage] = [
            SystemMessage(content=self.config.system_prompt),
        ]

        # Add conversation history (multi-turn support).
        profile_context = ""
        if conversation_context:
            summary = (conversation_context.get("summary") or "").strip()
            if summary:
                profile_context = (
                    f"PERSISTENT USER PROFILE AND MEMORY:\n{summary}\n\n"
                )

            # Replay the last 4 messages so the LLM knows the conversation.
            recent = (conversation_context.get("recent_messages") or [])[-4:]
            for msg in recent:
                role = msg.get("role")
                content = msg.get("content", "")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))

        # Final user message: profile + context + question + instructions.
        user_message = (
            f"{profile_context}"
            f"{retrieved_context}\n\n"
            f"USER QUESTION: {question}\n\n"
            "Instruction for reasoning and answer generation:\n"
            "Directly and concisely answer the question using the retrieved "
            "context. Avoid a repeated template, include only relevant "
            "details, use no blank lines between paragraphs, and follow "
            "the system prompt's formatting rules."
        )
        messages.append(HumanMessage(content=user_message))

        # ── Call the Groq LLM ───────────────────────────────
        logger.info("Generating answer with %s", self.config.groq_model)

        try:
            response = self.llm.invoke(messages)
            answer = self._extract_text(response)
            logger.info("Received answer with %d characters.", len(answer))
        except Exception as error:
            logger.exception("Groq answer generation failed.")
            raise RuntimeError(
                f"Groq answer generation failed: {error}"
            ) from error

        # ── Package the result ──────────────────────────────
        result = {
            "answer":           answer,
            "citations":        self._build_citations(chunks),
            "retrieved":        bool(chunks),
            "retrieved_chunks": self._serialise_chunks(chunks),
        }
        logger.info("Answer generation complete.")
        return result

    # ── Private helpers ─────────────────────────────────────────

    @staticmethod
    def _format_context(chunks: list[dict[str, Any]]) -> str:
        """Turn a list of chunk dicts into a labelled text block."""
        if not chunks:
            return (
                "RETRIEVED DOCUMENT CONTEXT:\n"
                "[No relevant document chunks found in the vector database. "
                "Politely tell the user that no relevant content was found "
                "and invite them to upload a document.]"
            )

        blocks = []
        for i, chunk in enumerate(chunks, start=1):
            meta = chunk.get("metadata") or {}
            source = (
                meta.get("source_file")
                or meta.get("source")
                or "uploaded document"
            )
            score = chunk.get("similarity_score", 0.0)
            text = chunk.get("text", "").strip()
            document_date = meta.get("document_date")
            date_source = meta.get("document_date_source", "unknown")
            mentioned_dates = meta.get("dates_mentioned") or []
            date_context = (
                f"\nDocument date: {document_date} ({date_source})"
                if document_date else ""
            )
            if mentioned_dates:
                if isinstance(mentioned_dates, str):
                    mentioned_dates = [mentioned_dates]
                date_context += (
                    f"\nDates mentioned: {', '.join(mentioned_dates)}"
                )
            blocks.append(
                f"[Document Chunk {i} | Source: {source} | "
                f"Similarity: {score:.4f}]{date_context}\n{text}"
            )

        return "RETRIEVED DOCUMENT CONTEXT:\n" + "\n\n".join(blocks)

    @staticmethod
    def _extract_text(response: Any) -> str:
        """Pull the plain-text answer out of a LangChain response object."""
        content = getattr(response, "content", "")
        if isinstance(content, list):
            return "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
            )
        return str(content)

    @staticmethod
    def _build_citations(chunks: list[dict[str, Any]]) -> list[str]:
        """Extract a unique, ordered list of source filenames."""
        return list(dict.fromkeys(
            (chunk.get("metadata") or {}).get("source_file")
            or (chunk.get("metadata") or {}).get("source", "")
            for chunk in chunks
            if (chunk.get("metadata") or {}).get("source_file")
            or (chunk.get("metadata") or {}).get("source")
        ))

    @staticmethod
    def _serialise_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert raw chunk dicts into a clean JSON-serialisable format."""
        serialised = []
        for chunk in chunks:
            meta = chunk.get("metadata") or {}
            dense_score = float(
                chunk.get("dense_score", chunk.get("similarity_score", 0.0))
            )
            reranker_score = chunk.get("reranker_score")
            reranker_score = (
                float(reranker_score) if reranker_score is not None else None
            )
            heading = (
                chunk.get("heading")
                or meta.get("heading")
                or meta.get("title")
                or meta.get("section")
                or "Section"
            )
            serialised.append({
                "id":               str(chunk.get("id", "")),
                "text":             str(chunk.get("text", "")),
                "similarity_score": float(
                    chunk.get("similarity_score", dense_score)
                ),
                "dense_score":      dense_score,
                "bm25_score":       float(chunk.get("bm25_score", 0.0)),
                "hybrid_score":     float(chunk.get("hybrid_score", 0.0)),
                "reranker_score":   reranker_score,
                "rerank_score":     reranker_score,
                "raw_score":        dense_score,
                "heading":          str(heading),
                "source":           str(
                    meta.get("source_file") or meta.get("source") or "document"
                ),
                "metadata": {
                    k: str(v) for k, v in meta.items() if k != "embedding"
                },
            })
        return serialised


def _print_retrieval_chunks(
    stage: str,
    chunks: list[dict[str, Any]],
) -> None:
    """Print IDs, scores, and short previews for one retrieval stage."""
    print(f"\n{stage} ({len(chunks)} chunks)")
    for rank, chunk in enumerate(chunks, start=1):
        text = " ".join(str(chunk.get("text", "")).split())
        reranker_score = chunk.get("reranker_score")
        reranker_text = (
            "unavailable"
            if reranker_score is None
            else f"{float(reranker_score):.4f}"
        )
        print(
            f"{rank}. id={chunk.get('id')} "
            f"dense={chunk.get('dense_score', 0.0):.4f} "
            f"bm25={chunk.get('bm25_score', 0.0):.4f} "
            f"hybrid={chunk.get('hybrid_score', 0.0):.4f} "
            f"reranker={reranker_text}"
        )
        print(f"   {text[:240]}{'...' if len(text) > 240 else ''}")


def run_retrieval_smoke() -> None:
    """Print hybrid and reranked chunks for three sample questions."""
    questions = (
        "Who heads the disciplinary committee (ISDC), and who is the convenor?",
        "What are the steps in the disciplinary process?",
        "Can my mother visit me at Gargi Hostel, and what are the visiting rules?",
    )
    store = QdrantVectorStore(DEFAULT_CONFIG)
    retriever = get_hybrid_retriever(store, DEFAULT_CONFIG)

    for question in questions:
        print(f"\nQuestion: {question}")
        hybrid_chunks, reranked_chunks = retriever.retrieve_stages(question)
        _print_retrieval_chunks("Hybrid top-K", hybrid_chunks)
        _print_retrieval_chunks("Reranked top-N", reranked_chunks)


if __name__ == "__main__":
    run_retrieval_smoke()
