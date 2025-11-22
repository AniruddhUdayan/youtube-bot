"""Indexer module for creating and managing FAISS indices."""

import pickle
import logging
from pathlib import Path
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from .utils import (
    get_embeddings,
    get_video_index_path,
    ensure_indices_dir,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)
from .ingest import TranscriptResult, TranscriptSegment

logger = logging.getLogger(__name__)


class IndexMetadata:
    """Metadata for a video index including timestamp mappings."""

    def __init__(
        self,
        video_id: str,
        chunk_timestamps: dict[str, float],
        chunk_texts: dict[str, str],
        num_chunks: int,
        segments: list[dict]
    ):
        self.video_id = video_id
        self.chunk_timestamps = chunk_timestamps  # chunk_id -> approx_start_second
        self.chunk_texts = chunk_texts  # chunk_id -> chunk text snippet
        self.num_chunks = num_chunks
        self.segments = segments  # Original transcript segments

    def get_chunk_start(self, chunk_id: str) -> float:
        """Get the approximate start time for a chunk."""
        return self.chunk_timestamps.get(chunk_id, 0.0)

    def get_chunk_snippet(self, chunk_id: str, max_length: int = 200) -> str:
        """Get a text snippet for a chunk."""
        text = self.chunk_texts.get(chunk_id, "")
        if len(text) > max_length:
            return text[:max_length] + "..."
        return text


class VideoIndexer:
    """Handles indexing and retrieval for video transcripts."""

    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        self._embeddings = None

    @property
    def embeddings(self):
        """Lazy load embeddings to avoid initialization errors on import."""
        if self._embeddings is None:
            self._embeddings = get_embeddings()
        return self._embeddings

    def index_transcript(
        self,
        transcript: TranscriptResult,
        force: bool = False
    ) -> tuple[int, IndexMetadata]:
        """
        Index a transcript and persist to FAISS.

        Args:
            transcript: TranscriptResult from ingestion
            force: Force re-indexing even if already exists

        Returns:
            Tuple of (num_chunks, IndexMetadata)
        """
        ensure_indices_dir()
        index_path = get_video_index_path(transcript.video_id)

        # Check if already indexed
        if not force and self._index_exists(index_path):
            logger.info(f"Index already exists for {transcript.video_id}, skipping")
            meta = self._load_metadata(index_path)
            return meta.num_chunks, meta

        # Create index directory
        index_path.mkdir(parents=True, exist_ok=True)

        # Split text into chunks
        chunks = self.text_splitter.split_text(transcript.full_text)
        logger.info(f"Split transcript into {len(chunks)} chunks")

        # Create documents with metadata
        documents = []
        chunk_timestamps = {}
        chunk_texts = {}

        for i, chunk_text in enumerate(chunks):
            chunk_id = f"chunk_{i}"

            # Find approximate start timestamp for this chunk
            approx_start = self._find_chunk_timestamp(
                chunk_text,
                transcript.segments
            )

            chunk_timestamps[chunk_id] = approx_start
            chunk_texts[chunk_id] = chunk_text

            doc = Document(
                page_content=chunk_text,
                metadata={
                    "chunk_id": chunk_id,
                    "video_id": transcript.video_id,
                    "approx_start": approx_start
                }
            )
            documents.append(doc)

        # Create FAISS index
        logger.info("Creating FAISS index...")
        vectorstore = FAISS.from_documents(documents, self.embeddings)

        # Save FAISS index
        vectorstore.save_local(str(index_path))
        logger.info(f"Saved FAISS index to {index_path}")

        # Create and save metadata
        metadata = IndexMetadata(
            video_id=transcript.video_id,
            chunk_timestamps=chunk_timestamps,
            chunk_texts=chunk_texts,
            num_chunks=len(chunks),
            segments=[s.to_dict() for s in transcript.segments]
        )
        self._save_metadata(index_path, metadata)

        return len(chunks), metadata

    def load_index(self, video_id: str) -> tuple[FAISS, IndexMetadata]:
        """
        Load a FAISS index and its metadata.

        Args:
            video_id: YouTube video ID

        Returns:
            Tuple of (FAISS vectorstore, IndexMetadata)

        Raises:
            FileNotFoundError: If index doesn't exist
        """
        index_path = get_video_index_path(video_id)

        if not self._index_exists(index_path):
            raise FileNotFoundError(
                f"No index found for video {video_id}. "
                f"Please call POST /ingest first."
            )

        # Load FAISS index
        vectorstore = FAISS.load_local(
            str(index_path),
            self.embeddings,
            allow_dangerous_deserialization=True
        )

        # Load metadata
        metadata = self._load_metadata(index_path)

        return vectorstore, metadata

    def get_retriever(self, video_id: str, k: int = 4):
        """
        Get a retriever for a video.

        Args:
            video_id: YouTube video ID
            k: Number of documents to retrieve

        Returns:
            LangChain retriever
        """
        vectorstore, _ = self.load_index(video_id)
        return vectorstore.as_retriever(search_kwargs={"k": k})

    def _find_chunk_timestamp(
        self,
        chunk_text: str,
        segments: list[TranscriptSegment]
    ) -> float:
        """
        Find the approximate start timestamp for a chunk.

        Looks for the earliest transcript segment that has text
        appearing in this chunk.
        """
        chunk_lower = chunk_text.lower()

        for segment in segments:
            segment_text_lower = segment.text.lower()
            # Check if a significant portion of segment text is in chunk
            if segment_text_lower in chunk_lower:
                return segment.start
            # Also check if chunk contains start of segment
            words = segment_text_lower.split()
            if len(words) >= 3:
                start_phrase = " ".join(words[:3])
                if start_phrase in chunk_lower:
                    return segment.start

        # Fallback: return 0 if no match found
        return 0.0

    def _index_exists(self, index_path: Path) -> bool:
        """Check if an index exists at the given path."""
        return (
            index_path.exists() and
            (index_path / "index.faiss").exists() and
            (index_path / "meta.pkl").exists()
        )

    def _save_metadata(self, index_path: Path, metadata: IndexMetadata):
        """Save index metadata to disk."""
        meta_path = index_path / "meta.pkl"
        with open(meta_path, "wb") as f:
            pickle.dump(metadata, f)
        logger.info(f"Saved metadata to {meta_path}")

    def _load_metadata(self, index_path: Path) -> IndexMetadata:
        """Load index metadata from disk."""
        meta_path = index_path / "meta.pkl"
        with open(meta_path, "rb") as f:
            return pickle.load(f)


# Global indexer instance
indexer = VideoIndexer()
