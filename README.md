# YoutubeCBX: YouTube Video RAG Helper

A FastAPI + Uvicorn web app for asking timestamp-grounded questions about a YouTube video using hybrid retrieval, reranking, timestamp routing, and persistent chat memory.

## Features
- Timestamp-preserving transcript ingestion and character-span chunking
- Supabase PostgreSQL (`pgvector`) for embeddings, raw transcript segments, and chat history
- Hybrid retrieval (dense PGVector + BM25) with FlashRank reranking
- Timestamp routing for direct time-range SQL lookups and point-in-time proximity boosting
- Context packing with overlap merging, relevance filtering, and token-budget caps
- Windowed conversational memory via `PostgresChatMessageHistory`

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Create a `.env` file with:
   ```env
   GOOGLE_API_KEY=your_gemini_api_key
   SUPABASE_DB_URL=postgresql+psycopg://user:password@host:port/dbname
   ```
3. Run the Supabase SQL setup (`raw_segments` table and `vector` extension) in the SQL Editor, and remove the duplicate manual chat-table creation block inside `SupabaseRAGStore._ensure_tables()` in `v2.py` if using `PostgresChatMessageHistory` defaults.

## Run Locally
```bash
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```
Open `http://127.0.0.1:8000` in your browser.

## Project Notes
- Free-tier embedding calls use batching with a cooldown to avoid RPM limits.
