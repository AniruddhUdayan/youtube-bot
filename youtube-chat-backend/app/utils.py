"""Utility functions for provider detection and configuration."""

import os
import logging
from typing import Tuple, Any
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants
INDICES_DIR = Path(__file__).parent.parent / "indices"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
DEFAULT_TOP_K = 4

# Provider constants
PROVIDER_OPENAI = "openai"
PROVIDER_ANTHROPIC = "anthropic"


class ProviderError(Exception):
    """Exception raised when provider configuration is invalid."""
    pass


def get_llm_provider() -> str:
    """Get the configured LLM provider."""
    provider = os.getenv("LLM_PROVIDER", PROVIDER_OPENAI).lower()
    if provider not in [PROVIDER_OPENAI, PROVIDER_ANTHROPIC, "claude"]:
        raise ProviderError(f"Invalid LLM_PROVIDER: {provider}. Must be 'openai' or 'anthropic'.")
    # Normalize 'claude' to 'anthropic'
    if provider == "claude":
        provider = PROVIDER_ANTHROPIC
    return provider


def get_embedding_provider() -> str:
    """Get the configured embedding provider."""
    provider = os.getenv("EMBEDDING_PROVIDER", PROVIDER_OPENAI).lower()
    if provider not in [PROVIDER_OPENAI, PROVIDER_ANTHROPIC, "claude"]:
        raise ProviderError(f"Invalid EMBEDDING_PROVIDER: {provider}. Must be 'openai' or 'anthropic'.")
    # Normalize 'claude' to 'anthropic'
    if provider == "claude":
        provider = PROVIDER_ANTHROPIC
    return provider


def get_api_key(provider: str) -> str:
    """Get the API key for a given provider."""
    if provider == PROVIDER_OPENAI:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise ProviderError(
                "OPENAI_API_KEY environment variable is required when using OpenAI provider. "
                "Please set it in your .env file or environment."
            )
        return key
    elif provider == PROVIDER_ANTHROPIC:
        key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("CLAUDE_API_KEY")
        if not key:
            raise ProviderError(
                "ANTHROPIC_API_KEY (or CLAUDE_API_KEY) environment variable is required when using Anthropic provider. "
                "Please set it in your .env file or environment."
            )
        return key
    else:
        raise ProviderError(f"Unknown provider: {provider}")


def get_llm():
    """Get the configured LLM instance."""
    provider = get_llm_provider()
    api_key = get_api_key(provider)

    if provider == PROVIDER_OPENAI:
        from langchain_openai import ChatOpenAI
        logger.info("Using OpenAI LLM provider")
        return ChatOpenAI(
            api_key=api_key,
            model="gpt-4o-mini",
            temperature=0.1
        )
    elif provider == PROVIDER_ANTHROPIC:
        from langchain_anthropic import ChatAnthropic
        logger.info("Using Anthropic LLM provider")
        return ChatAnthropic(
            api_key=api_key,
            model="claude-3-5-sonnet-20241022",
            temperature=0.1
        )
    else:
        raise ProviderError(f"Unknown provider: {provider}")


def get_embeddings():
    """Get the configured embeddings instance."""
    provider = get_embedding_provider()
    api_key = get_api_key(provider)

    if provider == PROVIDER_OPENAI:
        from langchain_openai import OpenAIEmbeddings
        logger.info("Using OpenAI embeddings provider")
        return OpenAIEmbeddings(api_key=api_key)
    elif provider == PROVIDER_ANTHROPIC:
        # Anthropic doesn't provide embeddings directly, so we use a compatible alternative
        # For production, you might want to use Voyage AI or other Anthropic-recommended embeddings
        # Here we fall back to OpenAI embeddings if available, or raise an error
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            from langchain_openai import OpenAIEmbeddings
            logger.info("Using OpenAI embeddings (Anthropic doesn't provide embeddings API)")
            return OpenAIEmbeddings(api_key=openai_key)
        else:
            # Try using sentence-transformers as a local fallback
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
                logger.info("Using HuggingFace embeddings as Anthropic fallback")
                return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
            except ImportError:
                raise ProviderError(
                    "Anthropic doesn't provide an embeddings API. "
                    "Please either set OPENAI_API_KEY for embeddings, "
                    "or install sentence-transformers: pip install langchain-huggingface sentence-transformers"
                )
    else:
        raise ProviderError(f"Unknown embedding provider: {provider}")


def get_video_index_path(video_id: str) -> Path:
    """Get the path to the index directory for a video."""
    return INDICES_DIR / video_id


def ensure_indices_dir():
    """Ensure the indices directory exists."""
    INDICES_DIR.mkdir(parents=True, exist_ok=True)


def is_video_indexed(video_id: str) -> bool:
    """Check if a video has been indexed."""
    index_path = get_video_index_path(video_id)
    return (index_path / "index.faiss").exists() and (index_path / "meta.pkl").exists()


def sanitize_error_message(error: Exception) -> str:
    """Sanitize error messages to avoid exposing secrets."""
    error_str = str(error)
    # Remove potential API keys from error messages
    for key_name in ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_API_KEY", "YT_API_KEY"]:
        key_value = os.getenv(key_name)
        if key_value and key_value in error_str:
            error_str = error_str.replace(key_value, "[REDACTED]")
    return error_str
