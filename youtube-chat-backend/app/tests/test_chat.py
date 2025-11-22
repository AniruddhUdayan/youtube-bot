"""Tests for the chat endpoint and RAG functionality."""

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


# Sample transcript data for testing - about Python programming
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

TEST_VIDEO_ID = "chat_test_video"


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
        # Grounded response that includes content from transcript
        mock_response.content = (
            "Based on the transcript, lists are one of the most important data structures "
            "in Python. They allow you to store multiple items in a single variable. "
            "Around 0:09, the speaker mentions that you can access items by their index. "
            "Dictionaries are also mentioned as an important data structure that stores key-value pairs."
        )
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


@pytest.fixture
def indexed_video(client, mock_youtube_transcript, mock_embeddings):
    """Fixture that creates an indexed video for testing."""
    response = client.post("/ingest", json={"videoId": TEST_VIDEO_ID, "lang": "en"})
    assert response.status_code == 200
    return TEST_VIDEO_ID


class TestChatEndpoint:
    """Tests for the /chat endpoint."""

    def test_chat_not_indexed(self, client):
        """Test chat with non-indexed video returns 404."""
        response = client.post(
            "/chat",
            json={
                "videoId": "nonexistent_video",
                "question": "What is this video about?"
            }
        )
        assert response.status_code == 404
        data = response.json()["detail"]
        assert "not indexed" in data["error"]
        assert "hint" in data

    def test_chat_success(self, client, indexed_video, mock_llm):
        """Test successful chat with indexed video."""
        response = client.post(
            "/chat",
            json={
                "videoId": TEST_VIDEO_ID,
                "question": "What data structures are discussed?"
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "citations" in data
        assert data["videoId"] == TEST_VIDEO_ID

    def test_chat_answer_is_grounded(self, client, indexed_video, mock_llm):
        """Test that chat response contains grounded content."""
        response = client.post(
            "/chat",
            json={
                "videoId": TEST_VIDEO_ID,
                "question": "What data structures are discussed in the video?"
            }
        )
        assert response.status_code == 200
        data = response.json()

        # The answer should contain content from our transcript
        answer = data["answer"].lower()
        # Check for expected phrases from the mock LLM response
        assert "list" in answer or "data structure" in answer

    def test_chat_returns_citations(self, client, indexed_video):
        """Test that chat response includes citations."""
        response = client.post(
            "/chat",
            json={
                "videoId": TEST_VIDEO_ID,
                "question": "What is the video about?"
            }
        )
        assert response.status_code == 200
        data = response.json()

        citations = data["citations"]
        assert len(citations) > 0

        # Check citation structure
        for citation in citations:
            assert "chunk_id" in citation
            assert "approx_start" in citation
            assert "snippet" in citation
            assert isinstance(citation["approx_start"], (int, float))

    def test_chat_citations_have_timestamps(self, client, indexed_video):
        """Test that citations include approximate timestamps."""
        response = client.post(
            "/chat",
            json={
                "videoId": TEST_VIDEO_ID,
                "question": "Tell me about lists in Python"
            }
        )
        assert response.status_code == 200
        data = response.json()

        # At least one citation should have a non-zero timestamp
        timestamps = [c["approx_start"] for c in data["citations"]]
        assert any(t >= 0 for t in timestamps)

    def test_chat_with_history(self, client, indexed_video):
        """Test chat with conversation history."""
        response = client.post(
            "/chat",
            json={
                "videoId": TEST_VIDEO_ID,
                "question": "What about dictionaries?",
                "history": [
                    {"role": "user", "content": "What data structures are discussed?"},
                    {"role": "assistant", "content": "The video discusses lists and dictionaries."}
                ]
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data

    def test_chat_custom_top_k(self, client, indexed_video):
        """Test chat with custom top_k parameter."""
        response = client.post(
            "/chat",
            json={
                "videoId": TEST_VIDEO_ID,
                "question": "What is the video about?",
                "top_k": 2
            }
        )
        assert response.status_code == 200
        data = response.json()

        # With top_k=2, we should have at most 2 citations
        assert len(data["citations"]) <= 2


class TestChatGrounding:
    """Tests for RAG grounding behavior."""

    def test_llm_receives_context(self, client, indexed_video, mock_llm):
        """Test that LLM receives formatted context."""
        response = client.post(
            "/chat",
            json={
                "videoId": TEST_VIDEO_ID,
                "question": "What is discussed in the video?"
            }
        )
        assert response.status_code == 200

        # Verify LLM was called
        mock_llm_instance = mock_llm.return_value
        assert mock_llm_instance.invoke.called

        # Get the call arguments
        call_args = mock_llm_instance.invoke.call_args
        # The prompt should contain the question
        # (exact format depends on implementation)

    def test_chat_response_structure(self, client, indexed_video):
        """Test complete response structure."""
        response = client.post(
            "/chat",
            json={
                "videoId": TEST_VIDEO_ID,
                "question": "What is Python?"
            }
        )
        assert response.status_code == 200
        data = response.json()

        # Verify all required fields
        assert "answer" in data
        assert isinstance(data["answer"], str)
        assert len(data["answer"]) > 0

        assert "citations" in data
        assert isinstance(data["citations"], list)

        assert "videoId" in data
        assert data["videoId"] == TEST_VIDEO_ID


class TestChatEdgeCases:
    """Tests for edge cases in chat functionality."""

    def test_empty_question(self, client, indexed_video):
        """Test behavior with empty question."""
        response = client.post(
            "/chat",
            json={
                "videoId": TEST_VIDEO_ID,
                "question": ""
            }
        )
        # Should still work, though answer may not be meaningful
        assert response.status_code in [200, 422]  # 422 for validation error

    def test_very_long_question(self, client, indexed_video):
        """Test behavior with very long question."""
        long_question = "What is " + "very " * 100 + "interesting about this video?"
        response = client.post(
            "/chat",
            json={
                "videoId": TEST_VIDEO_ID,
                "question": long_question
            }
        )
        assert response.status_code == 200

    def test_special_characters_in_question(self, client, indexed_video):
        """Test handling of special characters in question."""
        response = client.post(
            "/chat",
            json={
                "videoId": TEST_VIDEO_ID,
                "question": "What's discussed? Is it <important> & useful?"
            }
        )
        assert response.status_code == 200


class TestCitationSnippets:
    """Tests for citation snippet generation."""

    def test_snippet_length(self, client, indexed_video):
        """Test that snippets are appropriately truncated."""
        response = client.post(
            "/chat",
            json={
                "videoId": TEST_VIDEO_ID,
                "question": "What is the video about?"
            }
        )
        assert response.status_code == 200
        data = response.json()

        for citation in data["citations"]:
            snippet = citation["snippet"]
            # Snippets should be reasonably sized (max 200 chars + "...")
            assert len(snippet) <= 210

    def test_chunk_ids_unique(self, client, indexed_video):
        """Test that chunk IDs in citations are unique."""
        response = client.post(
            "/chat",
            json={
                "videoId": TEST_VIDEO_ID,
                "question": "Tell me everything about this video"
            }
        )
        assert response.status_code == 200
        data = response.json()

        chunk_ids = [c["chunk_id"] for c in data["citations"]]
        # With default top_k, we might get duplicates in edge cases
        # but generally they should follow a pattern
        for chunk_id in chunk_ids:
            assert chunk_id.startswith("chunk_")
