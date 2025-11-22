"""Pydantic models for request/response schemas."""

from typing import Optional
from pydantic import BaseModel, Field


# Request Models
class IngestRequest(BaseModel):
    """Request body for /ingest endpoint."""
    videoId: str = Field(..., description="YouTube video ID")
    lang: str = Field(default="en", description="Language code for transcript")
    force: bool = Field(default=False, description="Force re-indexing if already exists")


class IngestTranscriptRequest(BaseModel):
    """Request body for /ingest with raw transcript (fallback)."""
    videoId: str = Field(..., description="YouTube video ID")
    transcript: list[dict] = Field(..., description="List of transcript segments with start, duration, text")


class ChatRequest(BaseModel):
    """Request body for /chat endpoint."""
    videoId: str = Field(..., description="YouTube video ID")
    question: str = Field(..., description="User question about the video")
    history: Optional[list[dict]] = Field(default=None, description="Optional conversation history")
    top_k: int = Field(default=4, description="Number of chunks to retrieve")


# Response Models
class HealthResponse(BaseModel):
    """Response for /health endpoint."""
    status: str = "ok"


class IngestResponse(BaseModel):
    """Response for /ingest endpoint."""
    status: str
    videoId: str
    num_chunks: int


class StatusResponse(BaseModel):
    """Response for /status endpoint."""
    indexed: bool
    videoId: str


class TranscriptSegment(BaseModel):
    """A single transcript segment."""
    start: float
    duration: float
    text: str


class TranscriptResponse(BaseModel):
    """Response for /transcript endpoint."""
    transcript: str
    segments: list[TranscriptSegment]
    videoId: str


class Citation(BaseModel):
    """A citation from the retrieved context."""
    chunk_id: str
    approx_start: float
    snippet: str


class ChatResponse(BaseModel):
    """Response for /chat endpoint."""
    answer: str
    citations: list[Citation]
    videoId: str


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: Optional[str] = None
    suggestions: Optional[list[str]] = None
