"""RAG chain logic for question answering."""

import logging
from typing import Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from .utils import get_llm, DEFAULT_TOP_K
from .indexer import indexer, IndexMetadata
from .models import Citation, ChatResponse

logger = logging.getLogger(__name__)

# Grounding prompt template
GROUNDING_PROMPT = """You are a helpful assistant that answers questions about YouTube video content.
You must ONLY answer based on the provided transcript context. Do not use any external knowledge.

IMPORTANT RULES:
1. Only answer using information from the provided context
2. If the answer is not found in the context, respond with: "I don't know from the transcript."
3. When relevant, include approximate timestamps from the context
4. Keep answers concise and directly address the question
5. If the context contains timestamps, mention them in your answer (e.g., "Around 2:30, the speaker mentions...")

Context from the video transcript:
{context}

Question: {question}

Answer based only on the context above:"""

CHAT_PROMPT = ChatPromptTemplate.from_template(GROUNDING_PROMPT)


def format_context(docs: list[Document]) -> str:
    """Format retrieved documents into context string."""
    context_parts = []
    for doc in docs:
        start_time = doc.metadata.get("approx_start", 0)
        # Convert seconds to mm:ss format
        minutes = int(start_time // 60)
        seconds = int(start_time % 60)
        timestamp = f"{minutes}:{seconds:02d}"

        context_parts.append(
            f"[Timestamp ~{timestamp}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(context_parts)


def extract_citations(
    docs: list[Document],
    metadata: IndexMetadata
) -> list[Citation]:
    """Extract citations from retrieved documents."""
    citations = []
    for doc in docs:
        chunk_id = doc.metadata.get("chunk_id", "unknown")
        approx_start = doc.metadata.get("approx_start", 0)
        snippet = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content

        citations.append(Citation(
            chunk_id=chunk_id,
            approx_start=approx_start,
            snippet=snippet
        ))
    return citations


class RAGChain:
    """RAG chain for answering questions about video transcripts."""

    def __init__(self):
        self._llm = None

    @property
    def llm(self):
        """Lazy load LLM to avoid initialization errors on import."""
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    def answer_question(
        self,
        video_id: str,
        question: str,
        history: Optional[list[dict]] = None,
        top_k: int = DEFAULT_TOP_K
    ) -> ChatResponse:
        """
        Answer a question about a video using RAG.

        Args:
            video_id: YouTube video ID
            question: User's question
            history: Optional conversation history
            top_k: Number of chunks to retrieve

        Returns:
            ChatResponse with answer and citations
        """
        # Load index and metadata
        vectorstore, metadata = indexer.load_index(video_id)

        # Create retriever
        retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})

        # Retrieve relevant documents
        docs = retriever.invoke(question)
        logger.info(f"Retrieved {len(docs)} documents for question")

        # Format context
        context = format_context(docs)

        # Build the chain
        chain = CHAT_PROMPT | self.llm

        # Get answer
        response = chain.invoke({
            "context": context,
            "question": question
        })

        # Extract answer text
        answer_text = response.content if hasattr(response, 'content') else str(response)

        # Extract citations
        citations = extract_citations(docs, metadata)

        return ChatResponse(
            answer=answer_text,
            citations=citations,
            videoId=video_id
        )

    def answer_question_with_history(
        self,
        video_id: str,
        question: str,
        history: list[dict],
        top_k: int = DEFAULT_TOP_K
    ) -> ChatResponse:
        """
        Answer a question with conversation history context.

        Args:
            video_id: YouTube video ID
            question: User's question
            history: Conversation history as list of {"role": "user"|"assistant", "content": "..."}
            top_k: Number of chunks to retrieve

        Returns:
            ChatResponse with answer and citations
        """
        # Build a context-aware question from history
        if history:
            history_context = "\n".join([
                f"{msg['role'].title()}: {msg['content']}"
                for msg in history[-4:]  # Last 4 messages for context
            ])
            enhanced_question = f"Previous conversation:\n{history_context}\n\nNew question: {question}"
        else:
            enhanced_question = question

        return self.answer_question(video_id, enhanced_question, top_k=top_k)


# Global chain instance
rag_chain = RAGChain()
