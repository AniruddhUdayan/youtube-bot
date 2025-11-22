# YouTube RAG Backend

A backend that lets you **chat with any YouTube video** using AI. Ask questions about the video content and get answers with timestamps!

---

## Table of Contents

1. [What Does This Project Do?](#what-does-this-project-do)
2. [How It Works - The Big Picture](#how-it-works---the-big-picture)
3. [Understanding RAG (The Core Concept)](#understanding-rag-the-core-concept)
4. [Project File Structure Explained](#project-file-structure-explained)
5. [Detailed Code Walkthrough](#detailed-code-walkthrough)
6. [API Endpoints Explained](#api-endpoints-explained)
7. [Data Flow - Step by Step](#data-flow---step-by-step)
8. [Configuration & Environment Variables](#configuration--environment-variables)
9. [Quick Start Guide](#quick-start-guide)
10. [Example curl Commands](#example-curl-commands)
11. [Running Tests](#running-tests)
12. [Docker Setup](#docker-setup)
13. [Common Issues & Debugging](#common-issues--debugging)
14. [Future Improvements & TODOs](#future-improvements--todos)

---

## What Does This Project Do?

Imagine you watched a 2-hour YouTube video about Python programming. Later, you want to know "What did they say about dictionaries?" Instead of rewatching the whole video, you can:

1. **Give this app the video ID** (the part after `v=` in YouTube URLs)
2. **Ask any question** about the video
3. **Get an answer** with approximate timestamps so you can jump to that part!

**Example:**
- Video: `https://www.youtube.com/watch?v=dQw4w9WgXcQ`
- Video ID: `dQw4w9WgXcQ`
- Your Question: "What is the main topic discussed?"
- App's Answer: "The video discusses... (around 2:30)"

---

## How It Works - The Big Picture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           HIGH-LEVEL OVERVIEW                                │
└─────────────────────────────────────────────────────────────────────────────┘

STEP 1: INGESTION (Preparing the video for questions)
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   YouTube    │───▶│   Get the    │───▶│  Split into  │───▶│   Create     │
│   Video ID   │    │  Transcript  │    │   Chunks     │    │  Embeddings  │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
                                                                    │
                                                                    ▼
                                                            ┌──────────────┐
                                                            │  Save to     │
                                                            │  FAISS Index │
                                                            └──────────────┘

STEP 2: CHATTING (Asking questions)
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   Your       │───▶│   Find       │───▶│   Send to    │───▶│   Return     │
│   Question   │    │   Relevant   │    │   AI (LLM)   │    │   Answer +   │
│              │    │   Chunks     │    │   with       │    │   Citations  │
│              │    │   from Index │    │   Context    │    │              │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
```

---

## Understanding RAG (The Core Concept)

**RAG = Retrieval-Augmented Generation**

Think of it like this:

### Without RAG (Traditional AI):
```
You: "What did the video say about Python lists?"
AI: "Python lists are ordered collections..." (Generic answer from training data)
```
The AI doesn't actually know YOUR specific video!

### With RAG (This Project):
```
You: "What did the video say about Python lists?"
System:
  1. Searches your video's transcript
  2. Finds: "At 5:30, speaker said: Lists are amazing for storing data..."
  3. Sends this context + your question to AI
AI: "According to the video (around 5:30), lists are amazing for storing data..."
```
The AI answers based on YOUR specific video content!

### Why "Retrieval-Augmented"?
- **Retrieval**: We RETRIEVE relevant parts of the transcript
- **Augmented**: We AUGMENT (add to) the AI's knowledge with this context
- **Generation**: The AI GENERATES an answer using this context

---

## Project File Structure Explained

```
youtube-chat-backend/
│
├── app/                          # Main application code
│   │
│   ├── __init__.py              # Makes 'app' a Python package (empty file)
│   │
│   ├── main.py                  # THE ENTRY POINT - All API endpoints live here
│   │                            # This is where FastAPI receives HTTP requests
│   │
│   ├── models.py                # DATA STRUCTURES - Defines what data looks like
│   │                            # Request bodies, response formats, etc.
│   │
│   ├── utils.py                 # HELPER FUNCTIONS - Shared utilities
│   │                            # Provider detection, API key handling, paths
│   │
│   ├── ingest.py                # TRANSCRIPT FETCHING - Gets video transcripts
│   │                            # Uses youtube-transcript-api library
│   │
│   ├── indexer.py               # INDEXING ENGINE - Creates searchable index
│   │                            # Chunks text, creates embeddings, saves to FAISS
│   │
│   ├── chains.py                # AI CHAIN - The RAG logic
│   │                            # Retrieves context, formats prompt, calls LLM
│   │
│   └── tests/                   # TEST FILES - Verify code works correctly
│       ├── __init__.py
│       ├── test_ingest.py       # Tests for transcript fetching & indexing
│       └── test_chat.py         # Tests for chat functionality
│
├── indices/                     # STORAGE - Where video indexes are saved
│   │                            # Created automatically when you ingest a video
│   └── <videoId>/               # Each video gets its own folder
│       ├── index.faiss          # The vector index (searchable embeddings)
│       ├── index.pkl            # Pickle file with document data
│       └── meta.pkl             # Metadata (timestamps, chunk info)
│
├── .env.example                 # TEMPLATE - Example environment variables
├── .env                         # YOUR CONFIG - Your actual API keys (create this!)
├── requirements.txt             # DEPENDENCIES - Python packages needed
├── Dockerfile                   # DOCKER - For containerized deployment
└── README.md                    # THIS FILE - Documentation
```

---

## Detailed Code Walkthrough

### 1. `models.py` - Data Structures

**Purpose**: Defines the "shape" of data flowing through the app.

```python
# What a chat request looks like:
class ChatRequest:
    videoId: str      # e.g., "dQw4w9WgXcQ"
    question: str     # e.g., "What is this about?"
    history: list     # Previous conversation (optional)
    top_k: int        # How many chunks to retrieve (default: 4)

# What a chat response looks like:
class ChatResponse:
    answer: str       # The AI's answer
    citations: list   # List of sources with timestamps
    videoId: str      # Which video this is for
```

**When to modify**: Add new fields to requests/responses, change validation rules.

---

### 2. `utils.py` - Configuration & Helpers

**Purpose**: Central place for configuration and shared utilities.

**Key Functions:**

```python
get_llm_provider()      # Returns "openai" or "anthropic" based on env var
get_embedding_provider() # Returns which service to use for embeddings
get_api_key(provider)   # Gets the API key, raises error if missing
get_llm()               # Creates and returns the LLM instance
get_embeddings()        # Creates and returns the embeddings instance
is_video_indexed(id)    # Checks if a video has been indexed already
get_video_index_path(id) # Returns: indices/<videoId>/
```

**Important Variables:**
```python
INDICES_DIR = "indices/"     # Where all indexes are stored
CHUNK_SIZE = 1000            # Characters per chunk
CHUNK_OVERLAP = 200          # Overlap between chunks (for context continuity)
DEFAULT_TOP_K = 4            # How many chunks to retrieve by default
```

**When to modify**: Change chunk sizes, add new providers, modify paths.

---

### 3. `ingest.py` - Transcript Fetching

**Purpose**: Gets the transcript (subtitles/captions) from YouTube.

**How it works:**

```
YouTube Video ID
       │
       ▼
┌─────────────────────────────────┐
│  youtube-transcript-api         │
│  (Python library)               │
│                                 │
│  Tries to fetch transcript in:  │
│  1. Requested language (e.g. en)│
│  2. Any available language      │
│  3. Auto-generated captions     │
└─────────────────────────────────┘
       │
       ▼
TranscriptResult:
  - segments: [{start: 0.0, duration: 5.0, text: "Hello..."}, ...]
  - full_text: "Hello... world... etc"
  - video_id: "abc123"
```

**Key Classes:**
```python
TranscriptSegment    # One piece of transcript with start time, duration, text
TranscriptResult     # Complete transcript with all segments and full text
TranscriptError      # Custom error with helpful suggestions
```

**Error Handling:**
- `TranscriptsDisabled`: Video owner turned off captions
- `NoTranscriptFound`: No captions in requested language
- `VideoUnavailable`: Video is private/deleted/region-blocked

**When to modify**: Add new transcript sources, improve error messages, add language support.

---

### 4. `indexer.py` - The Indexing Engine

**Purpose**: Converts transcript into a searchable format.

**The Indexing Process:**

```
Full Transcript Text
"Welcome to this video about Python. Today we learn about lists.
 Lists are great. They store multiple items..."
       │
       ▼
┌─────────────────────────────────┐
│  Text Splitter                  │
│  (RecursiveCharacterTextSplitter)│
│                                 │
│  Splits into chunks of ~1000   │
│  chars with 200 char overlap   │
└─────────────────────────────────┘
       │
       ▼
Chunks:
  chunk_0: "Welcome to this video about Python. Today we learn..."
  chunk_1: "...we learn about lists. Lists are great. They store..."
  chunk_2: "...They store multiple items..."
       │
       ▼
┌─────────────────────────────────┐
│  Embeddings Model               │
│  (OpenAI/HuggingFace)           │
│                                 │
│  Converts text → numbers        │
│  "Lists are great" → [0.1, 0.3, │
│   -0.2, 0.8, ...]              │
└─────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────┐
│  FAISS Index                    │
│  (Facebook AI Similarity Search)│
│                                 │
│  Stores embeddings for fast     │
│  similarity search              │
└─────────────────────────────────┘
       │
       ▼
Saved to: indices/<videoId>/
  - index.faiss  (the vector index)
  - index.pkl    (the documents)
  - meta.pkl     (timestamps mapping)
```

**What are Embeddings?**
Embeddings convert text into numbers (vectors) that capture meaning:
- "dog" → [0.2, 0.8, 0.1, ...]
- "puppy" → [0.25, 0.75, 0.15, ...] (similar to dog!)
- "car" → [0.9, 0.1, 0.7, ...] (very different)

Similar meanings = similar numbers = easy to find related content!

**Key Class: `VideoIndexer`**
```python
index_transcript(transcript, force)  # Create index from transcript
load_index(video_id)                  # Load existing index
get_retriever(video_id, k)            # Get a retriever for searching
```

**Key Class: `IndexMetadata`**
```python
chunk_timestamps   # Maps chunk_0 → 15.5 seconds (when this chunk starts)
chunk_texts        # Maps chunk_0 → "actual text content..."
num_chunks         # Total number of chunks
segments           # Original transcript segments
```

**When to modify**: Change chunking strategy, add new vector stores (Pinecone, etc.), improve timestamp mapping.

---

### 5. `chains.py` - The RAG Chain

**Purpose**: Orchestrates retrieval and AI response generation.

**The Chat Flow:**

```
User Question: "What does the video say about lists?"
       │
       ▼
┌─────────────────────────────────┐
│  1. EMBED THE QUESTION          │
│                                 │
│  "What about lists?" →          │
│  [0.3, 0.7, 0.2, ...]          │
└─────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────┐
│  2. SEARCH FAISS INDEX          │
│                                 │
│  Find chunks with similar       │
│  embeddings (top 4 by default)  │
└─────────────────────────────────┘
       │
       ▼
Retrieved Chunks:
  [Timestamp ~0:15] "Lists are one of the most important..."
  [Timestamp ~1:30] "You can store multiple items in a list..."
  [Timestamp ~2:45] "Access items by their index..."
       │
       ▼
┌─────────────────────────────────┐
│  3. FORMAT THE PROMPT           │
│                                 │
│  "You are a helpful assistant.  │
│   Answer ONLY from context:     │
│   {retrieved chunks}            │
│   Question: {user question}"    │
└─────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────┐
│  4. CALL LLM                    │
│  (OpenAI GPT / Anthropic Claude)│
│                                 │
│  LLM generates grounded answer  │
└─────────────────────────────────┘
       │
       ▼
Response:
  answer: "According to the video, lists are important... (around 0:15)"
  citations: [{chunk_id: "chunk_0", approx_start: 15.0, snippet: "..."}]
```

**The Grounding Prompt** (in `GROUNDING_PROMPT`):
```
You are a helpful assistant that answers questions about YouTube video content.
You must ONLY answer based on the provided transcript context.

IMPORTANT RULES:
1. Only answer using information from the provided context
2. If the answer is not found, respond: "I don't know from the transcript."
3. Include approximate timestamps when relevant
...
```

This prompt is crucial! It tells the AI:
- DON'T use your general knowledge
- ONLY use the provided transcript chunks
- Say "I don't know" if the answer isn't in the chunks

**When to modify**: Improve the grounding prompt, change retrieval strategy, add conversation memory.

---

### 6. `main.py` - API Endpoints

**Purpose**: The "front door" - handles all HTTP requests.

**Endpoints Overview:**

| Method | Endpoint | Purpose |
|--------|----------|---------|
| GET | `/health` | Check if server is running |
| POST | `/ingest` | Index a YouTube video |
| POST | `/ingest/raw` | Index with your own transcript |
| GET | `/status` | Check if video is indexed |
| GET | `/transcript` | Get video transcript |
| POST | `/chat` | Ask questions about video |

**Request/Response Flow:**
```
HTTP Request
     │
     ▼
┌─────────────────┐
│  FastAPI        │
│  (main.py)      │
│                 │
│  Validates      │
│  request data   │
└─────────────────┘
     │
     ▼
┌─────────────────┐
│  Business Logic │
│  (ingest.py,    │
│   indexer.py,   │
│   chains.py)    │
└─────────────────┘
     │
     ▼
HTTP Response
(JSON format)
```

**Error Handling:**
- `400`: Bad request (no transcript, invalid video ID)
- `404`: Video not indexed yet
- `503`: Provider error (API key issues, service down)

**When to modify**: Add new endpoints, change response formats, add authentication.

---

## API Endpoints Explained

### GET /health
**What it does**: Simple check to see if the server is running.

**Request**: None
**Response**: `{"status": "ok"}`

**Use case**: Health checks, load balancer checks, debugging "is it even running?"

---

### POST /ingest
**What it does**: Downloads transcript, chunks it, creates embeddings, saves index.

**Request**:
```json
{
    "videoId": "dQw4w9WgXcQ",
    "lang": "en",
    "force": false
}
```

**Response** (success):
```json
{
    "status": "indexed",
    "videoId": "dQw4w9WgXcQ",
    "num_chunks": 42
}
```

**Response** (already indexed):
```json
{
    "status": "already_indexed",
    "videoId": "dQw4w9WgXcQ",
    "num_chunks": 42
}
```

**Parameters**:
- `videoId`: The YouTube video ID (required)
- `lang`: Language code like "en", "es", "fr" (default: "en")
- `force`: Set to `true` to re-index even if already done (default: false)

**What happens internally**:
1. Check if already indexed (skip if yes, unless force=true)
2. Call `fetch_transcript_with_fallback()` from ingest.py
3. Call `indexer.index_transcript()` from indexer.py
4. Save index to `indices/<videoId>/`

---

### POST /ingest/raw
**What it does**: Index a video using YOUR transcript (for videos without captions).

**Request**:
```json
{
    "videoId": "my_video",
    "transcript": [
        {"start": 0.0, "duration": 5.0, "text": "Hello everyone"},
        {"start": 5.0, "duration": 4.0, "text": "Today we discuss..."}
    ]
}
```

**Use case**: When YouTube video has no captions and you have your own transcript.

---

### GET /status
**What it does**: Check if a video has been indexed.

**Request**: `GET /status?videoId=dQw4w9WgXcQ`

**Response**:
```json
{
    "indexed": true,
    "videoId": "dQw4w9WgXcQ"
}
```

**What happens internally**:
1. Check if `indices/<videoId>/index.faiss` exists
2. Check if `indices/<videoId>/meta.pkl` exists
3. Return true only if both exist

---

### GET /transcript
**What it does**: Fetch and return the transcript (doesn't index it).

**Request**: `GET /transcript?videoId=dQw4w9WgXcQ&lang=en`

**Response**:
```json
{
    "transcript": "Full text of the transcript...",
    "segments": [
        {"start": 0.0, "duration": 5.0, "text": "Hello..."},
        {"start": 5.0, "duration": 4.0, "text": "Today..."}
    ],
    "videoId": "dQw4w9WgXcQ"
}
```

**Use case**: Preview transcript before indexing, get raw transcript for other uses.

---

### POST /chat
**What it does**: Ask a question about an indexed video.

**Request**:
```json
{
    "videoId": "dQw4w9WgXcQ",
    "question": "What programming concepts are discussed?",
    "history": [],
    "top_k": 4
}
```

**Response**:
```json
{
    "answer": "Based on the transcript, the video discusses Python lists and dictionaries. Around 2:30, the speaker explains that lists can store multiple items...",
    "citations": [
        {
            "chunk_id": "chunk_3",
            "approx_start": 150.5,
            "snippet": "Lists are one of the most important data structures..."
        },
        {
            "chunk_id": "chunk_7",
            "approx_start": 280.0,
            "snippet": "Dictionaries store key-value pairs..."
        }
    ],
    "videoId": "dQw4w9WgXcQ"
}
```

**Parameters**:
- `videoId`: Which video to ask about (required)
- `question`: Your question (required)
- `history`: Previous Q&A for context (optional)
- `top_k`: How many chunks to retrieve (default: 4)

**What happens internally**:
1. Check if video is indexed (404 if not)
2. Load FAISS index from `indices/<videoId>/`
3. Embed the question
4. Search for top_k similar chunks
5. Format chunks into context with timestamps
6. Send context + question to LLM
7. Return answer with citations

---

## Data Flow - Step by Step

### Complete Ingestion Flow

```
1. User calls: POST /ingest {"videoId": "abc123", "lang": "en"}
                    │
                    ▼
2. main.py receives request
   - Validates using IngestRequest model
   - Checks: is_video_indexed("abc123")?
   - If yes and force=false: return "already_indexed"
                    │
                    ▼
3. ingest.py: fetch_transcript_with_fallback("abc123", "en")
   - Calls YouTubeTranscriptApi.get_transcript()
   - Handles errors (no captions, video unavailable, etc.)
   - Returns TranscriptResult with segments
                    │
                    ▼
4. indexer.py: indexer.index_transcript(transcript)
   - Creates directory: indices/abc123/
   - Splits full_text into chunks (RecursiveCharacterTextSplitter)
   - For each chunk:
     - Find approximate timestamp
     - Create Document with metadata
   - Get embeddings for all chunks
   - Create FAISS index
   - Save: index.faiss, index.pkl, meta.pkl
                    │
                    ▼
5. main.py returns: {"status": "indexed", "videoId": "abc123", "num_chunks": 15}
```

### Complete Chat Flow

```
1. User calls: POST /chat {"videoId": "abc123", "question": "What is X?"}
                    │
                    ▼
2. main.py receives request
   - Validates using ChatRequest model
   - Checks: is_video_indexed("abc123")?
   - If no: return 404 "not indexed"
                    │
                    ▼
3. chains.py: rag_chain.answer_question("abc123", "What is X?")
                    │
                    ▼
4. indexer.py: indexer.load_index("abc123")
   - Load FAISS index from indices/abc123/
   - Load metadata from meta.pkl
   - Return (vectorstore, metadata)
                    │
                    ▼
5. chains.py: Search for relevant chunks
   - Create retriever from vectorstore
   - retriever.invoke("What is X?")
   - Returns top 4 most similar chunks
                    │
                    ▼
6. chains.py: Format context
   - For each chunk, add timestamp header
   - "[Timestamp ~2:30]\n{chunk text}"
   - Combine all chunks
                    │
                    ▼
7. chains.py: Call LLM
   - Format prompt with GROUNDING_PROMPT template
   - Add context and question
   - Call llm.invoke()
   - Get response
                    │
                    ▼
8. chains.py: Build response
   - Extract answer text
   - Build citations from retrieved chunks
   - Return ChatResponse
                    │
                    ▼
9. main.py returns JSON response to user
```

---

## Configuration & Environment Variables

### Required Variables

**For OpenAI (Recommended for beginners):**
```bash
LLM_PROVIDER=openai
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=sk-your-key-here
```

**For Anthropic/Claude:**
```bash
LLM_PROVIDER=anthropic
EMBEDDING_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-your-key-here
# Plus one of:
OPENAI_API_KEY=sk-xxx  # For embeddings (recommended)
# OR install sentence-transformers for local embeddings
```

### How Provider Detection Works

```python
# In utils.py:

def get_llm():
    provider = os.getenv("LLM_PROVIDER", "openai")  # Default: openai

    if provider == "openai":
        return ChatOpenAI(api_key=OPENAI_API_KEY, model="gpt-4o-mini")
    elif provider == "anthropic":
        return ChatAnthropic(api_key=ANTHROPIC_API_KEY, model="claude-3-5-sonnet")
```

### Why Anthropic Needs OpenAI for Embeddings

Anthropic (Claude) doesn't offer an embeddings API. So when you use Anthropic as LLM provider:
1. **Best option**: Also set `OPENAI_API_KEY` for embeddings
2. **Free option**: Don't set OpenAI key, system uses local HuggingFace model (`all-MiniLM-L6-v2`)

The local option is free but slightly less accurate.

---

## Quick Start Guide

### Step 1: Setup Environment

```bash
# Navigate to project
cd youtube-chat-backend

# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Configure API Keys

```bash
# Copy example file
cp .env.example .env

# Edit .env file and add your keys:
# OPENAI_API_KEY=sk-your-actual-key
```

### Step 3: Run Server

```bash
uvicorn app.main:app --reload --port 8000
```

### Step 4: Test It!

```bash
# Check health
curl http://localhost:8000/health

# Index a video
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"videoId": "dQw4w9WgXcQ"}'

# Ask a question
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"videoId": "dQw4w9WgXcQ", "question": "What is this video about?"}'
```

---

## Example curl Commands

### 1. Health Check
```bash
curl http://localhost:8000/health
# Expected: {"status":"ok"}
```

### 2. Ingest a Video
```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"videoId": "dQw4w9WgXcQ", "lang": "en"}'
# Expected: {"status":"indexed","videoId":"dQw4w9WgXcQ","num_chunks":X}
```

### 3. Check Status
```bash
curl "http://localhost:8000/status?videoId=dQw4w9WgXcQ"
# Expected: {"indexed":true,"videoId":"dQw4w9WgXcQ"}
```

### 4. Get Transcript
```bash
curl "http://localhost:8000/transcript?videoId=dQw4w9WgXcQ"
# Expected: {"transcript":"...","segments":[...],"videoId":"..."}
```

### 5. Chat with Video
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"videoId": "dQw4w9WgXcQ", "question": "What is this video about?"}'
# Expected: {"answer":"...","citations":[...],"videoId":"..."}
```

---

## Running Tests

### Run All Tests
```bash
pytest
```

### Run with Details
```bash
pytest -v
```

### Run Specific File
```bash
pytest app/tests/test_ingest.py
pytest app/tests/test_chat.py
```

### Run Specific Test
```bash
pytest app/tests/test_chat.py::TestChatEndpoint::test_chat_success
```

### Understanding Test Structure

Tests use **mocking** - they don't call real APIs!

```python
# In tests, we mock external services:
@pytest.fixture
def mock_youtube_transcript():
    with patch("app.ingest.YouTubeTranscriptApi") as mock:
        mock.get_transcript.return_value = SAMPLE_TRANSCRIPT  # Fake data
        yield mock
```

This means:
- Tests run without API keys
- Tests run without internet
- Tests are fast and reliable
- Tests don't cost money (no API calls)

---

## Docker Setup

### Build the Image
```bash
docker build -t youtube-rag-backend .
```

### Run the Container
```bash
docker run -d \
  --name youtube-rag \
  -p 8000:8000 \
  -e OPENAI_API_KEY=sk-your-key \
  -e LLM_PROVIDER=openai \
  -e EMBEDDING_PROVIDER=openai \
  -v $(pwd)/indices:/app/indices \
  youtube-rag-backend
```

**Important flags:**
- `-d`: Run in background
- `-p 8000:8000`: Map port 8000
- `-e`: Set environment variables
- `-v`: Mount indices folder (persist data!)

### Check Logs
```bash
docker logs youtube-rag
```

### Stop Container
```bash
docker stop youtube-rag
docker rm youtube-rag
```

---

## Common Issues & Debugging

### Issue: "OPENAI_API_KEY not set"
**Cause**: Missing or invalid API key
**Fix**:
```bash
# Check your .env file
cat .env
# Make sure it has: OPENAI_API_KEY=sk-xxx

# Or set directly:
export OPENAI_API_KEY=sk-your-key
```

### Issue: "No transcript found"
**Cause**: Video has no captions
**Fix**:
1. Try different language: `{"lang": "es"}`
2. Use `/ingest/raw` with your own transcript
3. Try a different video

### Issue: "Video not indexed"
**Cause**: Trying to chat before ingesting
**Fix**: Call `/ingest` first, then `/chat`

### Issue: "Index file not found"
**Cause**: `indices/` folder deleted or corrupted
**Fix**: Re-ingest the video with `force: true`

### Issue: Server crashes on startup
**Cause**: Usually missing dependencies or bad config
**Fix**:
```bash
# Check dependencies
pip install -r requirements.txt

# Check env file exists
ls -la .env

# Run with more logs
uvicorn app.main:app --reload --log-level debug
```

### Debugging Tips

1. **Check server logs**: Most errors are logged
2. **Use `/health`**: Verify server is running
3. **Use `/status`**: Verify video is indexed
4. **Check `indices/` folder**: Verify files exist
5. **Try with simple video first**: Test with a short video with captions

---

## Future Improvements & TODOs

Here are ideas for extending this project:

### Easy Improvements
- [ ] Add rate limiting to prevent API abuse
- [ ] Add caching for repeated questions
- [ ] Support more languages in transcript fetching
- [ ] Add endpoint to delete an index
- [ ] Add pagination for long transcripts

### Medium Improvements
- [ ] Add async/background processing for long videos
- [ ] Add user authentication (JWT)
- [ ] Support multiple videos in one chat session
- [ ] Add video metadata (title, channel) to responses
- [ ] Implement conversation memory across requests

### Advanced Improvements
- [ ] Swap FAISS for Pinecone/Weaviate (cloud vector store)
- [ ] Add streaming responses for chat
- [ ] Implement re-ranking for better retrieval
- [ ] Add support for video chapters
- [ ] Create a web UI frontend
- [ ] Add webhook support for async ingestion

### Code Quality
- [ ] Add more comprehensive error handling
- [ ] Add request validation middleware
- [ ] Add API versioning (v1, v2)
- [ ] Add OpenAPI schema customization
- [ ] Add logging to file (not just console)

---

## Quick Reference

| Task | Command/Location |
|------|-----------------|
| Start server | `uvicorn app.main:app --reload --port 8000` |
| Run tests | `pytest` |
| Add new endpoint | `app/main.py` |
| Change chunk size | `app/utils.py` → `CHUNK_SIZE` |
| Modify AI prompt | `app/chains.py` → `GROUNDING_PROMPT` |
| Add new provider | `app/utils.py` → `get_llm()` |
| Check if indexed | Look in `indices/<videoId>/` |
| API docs | `http://localhost:8000/docs` |

---

## Need Help?

1. Check the server logs first
2. Verify your `.env` file is correct
3. Make sure the video has captions
4. Try the `/health` endpoint
5. Run tests to verify setup: `pytest`

Happy coding! 🎉
