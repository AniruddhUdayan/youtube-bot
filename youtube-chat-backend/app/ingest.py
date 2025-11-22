"""Transcript ingestion module for fetching YouTube transcripts."""

import os
import logging
from typing import Optional

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)

logger = logging.getLogger(__name__)


class TranscriptError(Exception):
    """Exception raised when transcript fetching fails."""
    def __init__(self, message: str, suggestions: list[str] = None):
        self.message = message
        self.suggestions = suggestions or []
        super().__init__(self.message)


class TranscriptSegment:
    """Represents a single transcript segment."""
    def __init__(self, start: float, duration: float, text: str):
        self.start = start
        self.duration = duration
        self.text = text

    def to_dict(self) -> dict:
        return {
            "start": self.start,
            "duration": self.duration,
            "text": self.text
        }


class TranscriptResult:
    """Result of transcript fetching."""
    def __init__(self, segments: list[TranscriptSegment], full_text: str, video_id: str):
        self.segments = segments
        self.full_text = full_text
        self.video_id = video_id

    @property
    def segment_dicts(self) -> list[dict]:
        return [s.to_dict() for s in self.segments]


def fetch_transcript(video_id: str, lang: str = "en") -> TranscriptResult:
    """
    Fetch transcript for a YouTube video.

    Args:
        video_id: YouTube video ID
        lang: Language code for the transcript

    Returns:
        TranscriptResult with segments and full text

    Raises:
        TranscriptError: If transcript cannot be fetched
    """
    try:
        # Create API instance (new API style)
        ytt_api = YouTubeTranscriptApi()

        # First try to get transcript in requested language
        transcript_list = ytt_api.fetch(video_id, languages=[lang])

    except NoTranscriptFound:
        # Try to find any available transcript
        try:
            ytt_api = YouTubeTranscriptApi()
            transcript_list_obj = ytt_api.list(video_id)
            available_langs = [t.language_code for t in transcript_list_obj]

            # Try to get auto-generated or manual transcript
            try:
                transcript = transcript_list_obj.find_transcript([lang])
                transcript_list = transcript.fetch()
            except NoTranscriptFound:
                # Get first available transcript
                if available_langs:
                    first_transcript = next(iter(transcript_list_obj))
                    transcript_list = first_transcript.fetch()
                    logger.info(f"Using transcript in '{first_transcript.language_code}' instead of '{lang}'")
                else:
                    raise TranscriptError(
                        f"No transcripts available for video {video_id}",
                        suggestions=[
                            f"Try a different language. Available: {', '.join(available_langs)}" if available_langs else "No transcripts found",
                            "Use the POST /ingest/raw endpoint with raw transcript data",
                            "Try a different video that has captions enabled"
                        ]
                    )
        except TranscriptError:
            raise
        except Exception as e:
            raise TranscriptError(
                f"Could not find transcript in '{lang}' for video {video_id}",
                suggestions=[
                    "Try a different language (e.g., lang='en', lang='es')",
                    "Use the POST /ingest/raw endpoint with raw transcript data",
                    "Check if the video has captions enabled"
                ]
            )
    except TranscriptsDisabled:
        raise TranscriptError(
            f"Transcripts are disabled for video {video_id}",
            suggestions=[
                "The video owner has disabled transcripts/captions",
                "Use the POST /ingest/raw endpoint to provide your own transcript",
                "Try a different video"
            ]
        )
    except VideoUnavailable:
        raise TranscriptError(
            f"Video {video_id} is unavailable",
            suggestions=[
                "The video may be private, deleted, or region-restricted",
                "Check if the video ID is correct",
                "Try accessing the video directly on YouTube to verify"
            ]
        )
    except Exception as e:
        logger.error(f"Unexpected error fetching transcript: {e}")
        raise TranscriptError(
            f"Failed to fetch transcript: {str(e)}",
            suggestions=[
                "Check if the video ID is correct",
                "Ensure you have internet connectivity",
                "Try again later if this is a temporary issue"
            ]
        )

    # Convert to our segment format
    # Handle both old dict format and new FetchedTranscript format
    segments = []
    for item in transcript_list:
        if hasattr(item, 'start'):
            # New format: FetchedTranscriptSnippet object
            segments.append(TranscriptSegment(
                start=item.start,
                duration=item.duration,
                text=item.text
            ))
        else:
            # Old dict format
            segments.append(TranscriptSegment(
                start=item.get("start", 0),
                duration=item.get("duration", 0),
                text=item.get("text", "")
            ))

    # Build full text
    full_text = " ".join(s.text for s in segments)

    return TranscriptResult(
        segments=segments,
        full_text=full_text,
        video_id=video_id
    )


def fetch_transcript_with_fallback(video_id: str, lang: str = "en") -> TranscriptResult:
    """
    Fetch transcript with YouTube Data API fallback.

    First tries youtube-transcript-api, then falls back to YouTube Data API
    if YT_API_KEY is set.

    Args:
        video_id: YouTube video ID
        lang: Language code for the transcript

    Returns:
        TranscriptResult with segments and full text
    """
    try:
        return fetch_transcript(video_id, lang)
    except TranscriptError as e:
        # Check if we can try YouTube Data API as fallback
        yt_api_key = os.getenv("YT_API_KEY")
        if yt_api_key:
            logger.info("Attempting fallback to YouTube Data API...")
            try:
                return _fetch_transcript_via_data_api(video_id, lang, yt_api_key)
            except Exception as fallback_error:
                logger.error(f"YouTube Data API fallback also failed: {fallback_error}")
                # Re-raise original error with additional suggestion
                e.suggestions.append("YouTube Data API fallback also failed")
                raise e
        else:
            raise e


def _fetch_transcript_via_data_api(video_id: str, lang: str, api_key: str) -> TranscriptResult:
    """
    Fetch transcript using YouTube Data API.

    Note: YouTube Data API doesn't directly provide transcripts,
    but can list available caption tracks. The actual transcript
    download requires OAuth or the caption track download feature.

    This is a placeholder that falls back to the standard method
    but could be extended for more advanced use cases.
    """
    # YouTube Data API v3 doesn't directly provide transcript text
    # It only lists caption tracks and requires OAuth to download them
    # For now, we raise an error indicating this limitation
    raise TranscriptError(
        "YouTube Data API fallback not fully implemented",
        suggestions=[
            "YouTube Data API requires OAuth for caption downloads",
            "Use the POST /ingest/raw endpoint to provide your own transcript",
            "The youtube-transcript-api library is the recommended approach"
        ]
    )


def create_transcript_from_raw(video_id: str, raw_segments: list[dict]) -> TranscriptResult:
    """
    Create a TranscriptResult from raw transcript data.

    Args:
        video_id: YouTube video ID
        raw_segments: List of dicts with 'start', 'duration', 'text' keys

    Returns:
        TranscriptResult with segments and full text
    """
    segments = [
        TranscriptSegment(
            start=item.get("start", 0),
            duration=item.get("duration", 0),
            text=item.get("text", "")
        )
        for item in raw_segments
    ]

    full_text = " ".join(s.text for s in segments)

    return TranscriptResult(
        segments=segments,
        full_text=full_text,
        video_id=video_id
    )
