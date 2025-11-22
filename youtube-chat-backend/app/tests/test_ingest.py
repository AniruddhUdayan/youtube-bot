"""Tests for transcript ingestion and indexing."""

import os
import shutil
import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path

from fastapi.testclient import TestClient


# Mock environment variables before importing app modules
@pytest.fixture(autouse=True)
def mock_env_vars(monkeypatch):
    """Set up mock environment variables for tests."""
    monkeypatch.setenv("OPENAI_API_KEY", "test-api-key")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "openai")


# Sample transcript data for testing
SAMPLE_TRANSCRIPT = [
    {"start": 0.0, "duration": 5.0, "text": "Welcome to this video about Python programming."},
    {"start": 5.0, "duration": 4.5, "text": "Today we will learn about data structures."},
    {"start": 9.5, "duration": 6.0, "text": "Lists are one of the most important data structures in Python."},
    {"start": 15.5, "duration": 5.5, "text": "They allow you to store multiple items in a single variable."},
    {"start": 21.0, "duration": 4.0, "text": "You can access items by their index."},
    {"start": 25.0, "duration": 5.0, "text": "Dictionaries are another important data structure."},
    {"start": 30.0, "duration": 4.5, "text": "They store key-value pairs."},
    {"start": 34.5, "duration": 5.0, "text": "Thank you for watching this tutorial."},
]

TEST_VIDEO_ID = "test_video_123"


@pytest.fixture
def mock_youtube_transcript():
    """Mock the YouTube transcript API."""
    with patch("app.ingest.YouTubeTranscriptApi") as mock:
        mock.get_transcript.return_value = SAMPLE_TRANSCRIPT
        yield mock


@pytest.fixture
def mock_embeddings():
    """Mock the embeddings model."""
    with patch("app.utils.get_embeddings") as mock:
        mock_embedding = MagicMock()
        # Return a list of fake embeddings (384 dimensions for testing)
        mock_embedding.embed_documents.return_value = [[0.1] * 384 for _ in range(10)]
        mock_embedding.embed_query.return_value = [0.1] * 384
        mock.return_value = mock_embedding
        yield mock


@pytest.fixture
def mock_llm():
    """Mock the LLM."""
    with patch("app.utils.get_llm") as mock:
        mock_llm_instance = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "This is a test answer about Python programming."
        mock_llm_instance.invoke.return_value = mock_response
        mock.return_value = mock_llm_instance
        yield mock


@pytest.fixture
def clean_test_indices():
    """Clean up test indices before and after tests."""
    test_index_path = Path(__file__).parent.parent.parent / "indices" / TEST_VIDEO_ID
    # Clean up before
    if test_index_path.exists():
        shutil.rmtree(test_index_path)
    yield
    # Clean up after
    if test_index_path.exists():
        shutil.rmtree(test_index_path)


@pytest.fixture
def client(mock_youtube_transcript, mock_embeddings, mock_llm, clean_test_indices):
    """Create a test client with all necessary mocks."""
    from app.main import app
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for the /health endpoint."""

    def test_health_check(self, client):
        """Test that health endpoint returns ok status."""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


class TestIngestEndpoint:
    """Tests for the /ingest endpoint."""

    def test_ingest_success(self, client, mock_youtube_transcript, mock_embeddings):
        """Test successful video ingestion."""
        response = client.post(
            "/ingest",
            json={"videoId": TEST_VIDEO_ID, "lang": "en"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "indexed"
        assert data["videoId"] == TEST_VIDEO_ID
        assert data["num_chunks"] > 0

    def test_ingest_creates_index_files(self, client, mock_youtube_transcript, mock_embeddings):
        """Test that ingestion creates the expected index files."""
        response = client.post(
            "/ingest",
            json={"videoId": TEST_VIDEO_ID, "lang": "en"}
        )
        assert response.status_code == 200

        # Check that index files were created
        index_path = Path(__file__).parent.parent.parent / "indices" / TEST_VIDEO_ID
        assert index_path.exists()
        assert (index_path / "index.faiss").exists()
        assert (index_path / "meta.pkl").exists()

    def test_ingest_already_indexed(self, client, mock_youtube_transcript, mock_embeddings):
        """Test that re-ingestion without force returns already_indexed."""
        # First ingestion
        client.post("/ingest", json={"videoId": TEST_VIDEO_ID, "lang": "en"})

        # Second ingestion without force
        response = client.post(
            "/ingest",
            json={"videoId": TEST_VIDEO_ID, "lang": "en"}
        )
        assert response.status_code == 200
        assert response.json()["status"] == "already_indexed"

    def test_ingest_with_force(self, client, mock_youtube_transcript, mock_embeddings):
        """Test that force=True re-indexes the video."""
        # First ingestion
        client.post("/ingest", json={"videoId": TEST_VIDEO_ID, "lang": "en"})

        # Force re-ingestion
        response = client.post(
            "/ingest",
            json={"videoId": TEST_VIDEO_ID, "lang": "en", "force": True}
        )
        assert response.status_code == 200
        assert response.json()["status"] == "indexed"

    def test_ingest_transcript_error(self, client):
        """Test ingestion with transcript error."""
        with patch("app.ingest.YouTubeTranscriptApi") as mock:
            from youtube_transcript_api._errors import TranscriptsDisabled
            mock.get_transcript.side_effect = TranscriptsDisabled("test_video")

            response = client.post(
                "/ingest",
                json={"videoId": "invalid_video", "lang": "en"}
            )
            assert response.status_code == 400
            data = response.json()["detail"]
            assert "error" in data
            assert "suggestions" in data


class TestStatusEndpoint:
    """Tests for the /status endpoint."""

    def test_status_not_indexed(self, client):
        """Test status for non-indexed video."""
        response = client.get("/status", params={"videoId": "nonexistent_video"})
        assert response.status_code == 200
        assert response.json()["indexed"] is False

    def test_status_indexed(self, client, mock_youtube_transcript, mock_embeddings):
        """Test status for indexed video."""
        # First ingest
        client.post("/ingest", json={"videoId": TEST_VIDEO_ID, "lang": "en"})

        # Then check status
        response = client.get("/status", params={"videoId": TEST_VIDEO_ID})
        assert response.status_code == 200
        assert response.json()["indexed"] is True


class TestTranscriptEndpoint:
    """Tests for the /transcript endpoint."""

    def test_get_transcript(self, client, mock_youtube_transcript):
        """Test fetching transcript."""
        response = client.get("/transcript", params={"videoId": TEST_VIDEO_ID})
        assert response.status_code == 200
        data = response.json()
        assert "transcript" in data
        assert "segments" in data
        assert len(data["segments"]) == len(SAMPLE_TRANSCRIPT)

    def test_transcript_segments_structure(self, client, mock_youtube_transcript):
        """Test that transcript segments have correct structure."""
        response = client.get("/transcript", params={"videoId": TEST_VIDEO_ID})
        assert response.status_code == 200
        data = response.json()

        for segment in data["segments"]:
            assert "start" in segment
            assert "duration" in segment
            assert "text" in segment


class TestIngestRawEndpoint:
    """Tests for the /ingest/raw endpoint."""

    def test_ingest_raw_transcript(self, client, mock_embeddings):
        """Test ingestion with raw transcript data."""
        response = client.post(
            "/ingest/raw",
            json={
                "videoId": TEST_VIDEO_ID,
                "transcript": SAMPLE_TRANSCRIPT
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "indexed"
        assert data["videoId"] == TEST_VIDEO_ID
        assert data["num_chunks"] > 0


class TestMetadataMapping:
    """Tests for timestamp metadata mapping."""

    def test_metadata_contains_timestamps(self, client, mock_youtube_transcript, mock_embeddings):
        """Test that metadata includes timestamp mapping."""
        import pickle

        # Ingest video
        client.post("/ingest", json={"videoId": TEST_VIDEO_ID, "lang": "en"})

        # Load metadata
        meta_path = Path(__file__).parent.parent.parent / "indices" / TEST_VIDEO_ID / "meta.pkl"
        with open(meta_path, "rb") as f:
            metadata = pickle.load(f)

        # Check timestamp mapping exists
        assert hasattr(metadata, "chunk_timestamps")
        assert len(metadata.chunk_timestamps) > 0

        # Check all chunk IDs have timestamps
        for chunk_id in metadata.chunk_timestamps:
            assert isinstance(metadata.chunk_timestamps[chunk_id], float)

    def test_metadata_contains_segments(self, client, mock_youtube_transcript, mock_embeddings):
        """Test that metadata includes original segments."""
        import pickle

        # Ingest video
        client.post("/ingest", json={"videoId": TEST_VIDEO_ID, "lang": "en"})

        # Load metadata
        meta_path = Path(__file__).parent.parent.parent / "indices" / TEST_VIDEO_ID / "meta.pkl"
        with open(meta_path, "rb") as f:
            metadata = pickle.load(f)

        # Check segments exist
        assert hasattr(metadata, "segments")
        assert len(metadata.segments) == len(SAMPLE_TRANSCRIPT)
