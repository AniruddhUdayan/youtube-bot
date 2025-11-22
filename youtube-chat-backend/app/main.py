"""FastAPI application for YouTube RAG backend."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse

from .models import (
    HealthResponse,
    IngestRequest,
    IngestTranscriptRequest,
    IngestResponse,
    StatusResponse,
    TranscriptResponse,
    TranscriptSegment,
    ChatRequest,
    ChatResponse,
    ErrorResponse,
)
from .ingest import (
    fetch_transcript_with_fallback,
    create_transcript_from_raw,
    TranscriptError,
)
from .indexer import indexer
from .chains import rag_chain
from .utils import (
    is_video_indexed,
    ensure_indices_dir,
    sanitize_error_message,
    ProviderError,
    get_llm_provider,
    get_embedding_provider,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    logger.info("Starting YouTube RAG Backend...")
    ensure_indices_dir()

    # Log provider configuration
    try:
        llm_provider = get_llm_provider()
        embedding_provider = get_embedding_provider()
        logger.info(f"LLM Provider: {llm_provider}")
        logger.info(f"Embedding Provider: {embedding_provider}")
    except ProviderError as e:
        logger.warning(f"Provider configuration warning: {e}")

    yield

    # Shutdown
    logger.info("Shutting down YouTube RAG Backend...")


app = FastAPI(
    title="YouTube RAG Backend",
    description="A RAG pipeline for YouTube video transcripts with chat capabilities",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(status="ok")


@app.post("/ingest", response_model=IngestResponse)
async def ingest_video(request: IngestRequest):
    """
    Ingest a YouTube video transcript.

    Fetches the transcript, chunks it, creates embeddings,
    and persists the FAISS index.
    """
    try:
        # Check if already indexed (unless force=True)
        if not request.force and is_video_indexed(request.videoId):
            # Load existing metadata to get chunk count
            _, metadata = indexer.load_index(request.videoId)
            return IngestResponse(
                status="already_indexed",
                videoId=request.videoId,
                num_chunks=metadata.num_chunks
            )

        # Fetch transcript
        logger.info(f"Fetching transcript for video {request.videoId}")
        transcript = fetch_transcript_with_fallback(request.videoId, request.lang)

        # Index transcript
        logger.info(f"Indexing transcript for video {request.videoId}")
        num_chunks, _ = indexer.index_transcript(transcript, force=request.force)

        return IngestResponse(
            status="indexed",
            videoId=request.videoId,
            num_chunks=num_chunks
        )

    except TranscriptError as e:
        logger.error(f"Transcript error: {e.message}")
        raise HTTPException(
            status_code=400,
            detail={
                "error": e.message,
                "suggestions": e.suggestions
            }
        )
    except ProviderError as e:
        logger.error(f"Provider error: {e}")
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Provider configuration error",
                "detail": str(e)
            }
        )
    except Exception as e:
        logger.error(f"Unexpected error during ingestion: {e}")
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Failed to ingest video",
                "detail": sanitize_error_message(e)
            }
        )


@app.post("/ingest/raw", response_model=IngestResponse)
async def ingest_raw_transcript(request: IngestTranscriptRequest):
    """
    Ingest a raw transcript provided by the client.

    Use this endpoint when the video doesn't have captions
    or when you want to provide your own transcript.
    """
    try:
        # Create transcript from raw data
        transcript = create_transcript_from_raw(request.videoId, request.transcript)

        # Index transcript
        logger.info(f"Indexing raw transcript for video {request.videoId}")
        num_chunks, _ = indexer.index_transcript(transcript, force=True)

        return IngestResponse(
            status="indexed",
            videoId=request.videoId,
            num_chunks=num_chunks
        )

    except ProviderError as e:
        logger.error(f"Provider error: {e}")
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Provider configuration error",
                "detail": str(e)
            }
        )
    except Exception as e:
        logger.error(f"Unexpected error during raw ingestion: {e}")
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Failed to ingest raw transcript",
                "detail": sanitize_error_message(e)
            }
        )


@app.get("/status", response_model=StatusResponse)
async def check_status(videoId: str = Query(..., description="YouTube video ID")):
    """Check if a video has been indexed."""
    indexed = is_video_indexed(videoId)
    return StatusResponse(indexed=indexed, videoId=videoId)


@app.get("/transcript", response_model=TranscriptResponse)
async def get_transcript(
    videoId: str = Query(..., description="YouTube video ID"),
    lang: str = Query(default="en", description="Language code")
):
    """
    Fetch and return the transcript for a video.

    This fetches the transcript but does not index it.
    """
    try:
        transcript = fetch_transcript_with_fallback(videoId, lang)

        segments = [
            TranscriptSegment(
                start=s.start,
                duration=s.duration,
                text=s.text
            )
            for s in transcript.segments
        ]

        return TranscriptResponse(
            transcript=transcript.full_text,
            segments=segments,
            videoId=videoId
        )

    except TranscriptError as e:
        logger.error(f"Transcript error: {e.message}")
        raise HTTPException(
            status_code=400,
            detail={
                "error": e.message,
                "suggestions": e.suggestions
            }
        )
    except Exception as e:
        logger.error(f"Unexpected error fetching transcript: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to fetch transcript",
                "detail": sanitize_error_message(e)
            }
        )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Chat with a video using RAG.

    Retrieves relevant transcript chunks and generates
    a grounded answer based on the video content.
    """
    try:
        # Check if video is indexed
        if not is_video_indexed(request.videoId):
            raise HTTPException(
                status_code=404,
                detail={
                    "error": f"Video {request.videoId} is not indexed",
                    "hint": "Please call POST /ingest first to index the video"
                }
            )

        # Get answer using RAG chain
        if request.history:
            response = rag_chain.answer_question_with_history(
                video_id=request.videoId,
                question=request.question,
                history=request.history,
                top_k=request.top_k
            )
        else:
            response = rag_chain.answer_question(
                video_id=request.videoId,
                question=request.question,
                top_k=request.top_k
            )

        return response

    except FileNotFoundError as e:
        logger.error(f"Index not found: {e}")
        raise HTTPException(
            status_code=404,
            detail={
                "error": str(e),
                "hint": "Please call POST /ingest first to index the video"
            }
        )
    except ProviderError as e:
        logger.error(f"Provider error: {e}")
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Provider configuration error",
                "detail": str(e)
            }
        )
    except Exception as e:
        logger.error(f"Unexpected error during chat: {e}")
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Failed to process chat request",
                "detail": sanitize_error_message(e)
            }
        )


# Error handlers
@app.exception_handler(ProviderError)
async def provider_error_handler(request, exc: ProviderError):
    """Handle provider configuration errors."""
    return JSONResponse(
        status_code=503,
        content={
            "error": "Provider configuration error",
            "detail": str(exc)
        }
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
