## Getting all the required imports
from __future__ import annotations

import math
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Optional

import psycopg
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.messages import trim_messages
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector, PostgresChatMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from youtube_transcript_api import YouTubeTranscriptApi, YouTubeTranscriptApiException


## Setting up a few things
@dataclass
class RAGConfig:
    """Centralized settings for models, storage, retrieval, and chat memory."""

    # [EDIT] Load GOOGLE_API_KEY and SUPABASE_DB_URL from .env; never hardcode keys.
    llm_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "models/gemini-embedding-001"
    temperature: float = 0.2

    # Transcript & chunking
    languages: tuple[str, ...] = ("en",)
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Supabase / PGVector
    collection_name: str = "youtube_transcripts"
    segments_table: str = "raw_segments"
    chat_table: str = "chat_message_history"
    embed_batch_size: int = 50
    embed_cooldown_sec: int = 65  # to not get rpm hit error on free api key 

    # Retrieval & reranking
    dense_k: int = 5
    bm25_k: int = 5
    hybrid_weights: tuple[float, float] = (0.5, 0.5)
    rerank_model: str = "ms-marco-MiniLM-L-12-v2"
    rerank_top_n: int = 5
    min_relevance_score: float = 0.05
    max_context_tokens: int = 2500

    # Timestamp routing & proximity boost
    decay_window_sec: float = 90.0
    boost_weight: float = 0.5

    # Memory
    history_window_messages: int = 6  # 3 Q&A pairs

## Special class for handling direct timestamp queries
class TimestampRoute(BaseModel):
    mode: Literal["range", "point", "normal"] = Field(
        description=(
            "'range' if summarizing/explaining a span between two times; "
            "'point' if anchored around one timestamp; "
            "'normal' if no video timestamp reference."
        )
    )
    start_sec: Optional[float] = Field(None, description="Start time in seconds (range/point)")
    end_sec: Optional[float] = Field(None, description="End time in seconds (range only)")

# Data Models
@dataclass
class TranscriptSegment:
    """Single YouTube caption snippet with character offsets in the joined text."""

    video_id: str
    start_time: float
    end_time: float
    text: str
    start_char: int
    end_char: int

@dataclass
class TranscriptBundle:
    """Full transcript plus segment map needed for timestamp alignment."""

    video_id: str
    text: str
    segments: list[TranscriptSegment]

# Data ingestion & Chunking
class YouTubeTranscriptIngestor:
    """Fetches transcripts and maps character spans back to video timestamps."""

    def __init__(self, languages: tuple[str, ...] = ("en",)) -> None:
        self.languages = languages
        self._api = YouTubeTranscriptApi()

    def fetch(self, video_id: str) -> TranscriptBundle:
        """Fetch English transcript and compute inclusive char spans per snippet."""
        try:
            snippets = self._api.fetch(video_id, languages=list(self.languages))
        except YouTubeTranscriptApiException as exc:
            raise RuntimeError(
                f"Transcript fetch failed for {video_id} ({type(exc).__name__}): {exc}"
            ) from exc

        segments: list[TranscriptSegment] = []
        parts: list[str] = []
        cursor = 0

        for item in snippets:
            text = item.text.strip()
            if not text:
                continue
            start_char = cursor
            end_char = cursor + len(text) - 1
            start_time = float(item.start)
            end_time = round(float(item.start) + float(item.duration), 2)

            segments.append(
                TranscriptSegment(
                    video_id=video_id,
                    start_time=start_time,
                    end_time=end_time,
                    text=text,
                    start_char=start_char,
                    end_char=end_char,
                )
            )
            parts.append(text)
            cursor += len(text) + 1  # +1 for the single space used when joining

        return TranscriptBundle(
            video_id=video_id,
            text=" ".join(parts),
            segments=segments,
        )

class TimestampChunker:
    """Splits a transcript with character indices and attaches timestamp metadata."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        # [EDIT] Swap splitter here if you test semantic/sentence chunking later.
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
        )

    def chunk(self, bundle: TranscriptBundle) -> list[Document]:
        docs = self.splitter.create_documents([bundle.text])
        enriched: list[Document] = []

        for i, doc in enumerate(docs):
            start_idx = int(doc.metadata.get("start_index", 0))
            end_idx = start_idx + len(doc.page_content) - 1
            overlap_start = (
                int(docs[i + 1].metadata["start_index"]) if i + 1 < len(docs) else None
            )

            matched = [
                seg
                for seg in bundle.segments
                if seg.end_char >= start_idx and seg.start_char <= end_idx
            ]

            doc.metadata.update(
                {
                    "video_id": bundle.video_id,
                    "chunk_index": i,
                    "start_index": start_idx,
                    "end_index": end_idx,
                    "overlap_start_index": overlap_start,
                    "start_timestamp": matched[0].start_time if matched else None,
                    "end_timestamp": matched[-1].end_time if matched else None,
                }
            )
            enriched.append(doc)

        return enriched

# Storage (Supabase Postgres + PGVector + Chat History)
class SupabaseRAGStore:
    """Manages raw transcript segments, PGVector embeddings, and chat sessions."""

    def __init__(self, db_url: str, embeddings: GoogleGenerativeAIEmbeddings, config: RAGConfig) -> None:
        if not db_url:
            raise ValueError("SUPABASE_DB_URL is missing. Set it in your .env file.")
        self.db_url = db_url
        self.raw_db_url = db_url.replace("postgresql+psycopg://", "postgresql://")
        self.config = config

        # Keep a reusable psycopg connection for direct timestamp-range queries.
        self.conn = psycopg.connect(self.raw_db_url, autocommit=True)
        self._ensure_tables()

        self.vector_store = PGVector(
            embeddings=embeddings,
            collection_name=config.collection_name,
            connection=self.db_url,
            use_jsonb=True,
        )

    def _ensure_tables(self) -> None:
        """Create `raw_segments` and `chat_message_history` if not already present."""
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.config.segments_table} (
                    video_id TEXT NOT NULL,
                    seg_index INTEGER NOT NULL,
                    start_time DOUBLE PRECISION NOT NULL,
                    end_time DOUBLE PRECISION NOT NULL,
                    text TEXT NOT NULL,
                    PRIMARY KEY (video_id, seg_index)
                );
                """
            )
            cur.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_{self.config.segments_table}_video_time
                ON {self.config.segments_table} (video_id, start_time, end_time);
                """
            )
        PostgresChatMessageHistory.create_tables(self.conn, self.config.chat_table)

    def upsert_segments(self, bundle: TranscriptBundle) -> None:
        """Idempotently store raw timestamped segments for SQL range lookups."""
        rows = [
            (bundle.video_id, idx, seg.start_time, seg.end_time, seg.text)
            for idx, seg in enumerate(bundle.segments)
        ]
        if not rows:
            return

        with self.conn.cursor() as cur:
            cur.executemany(
                f"""
                INSERT INTO {self.config.segments_table}
                    (video_id, seg_index, start_time, end_time, text)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (video_id, seg_index) DO UPDATE SET
                    start_time = EXCLUDED.start_time,
                    end_time = EXCLUDED.end_time,
                    text = EXCLUDED.text;
                """,
                rows,
            )

    def fetch_segments_in_range(
        self, video_id: str, start_sec: float, end_sec: float
    ) -> list[tuple[float, float, str]]:
        """Query raw segments overlapping [start_sec, end_sec] for a specific video."""
        low, high = min(start_sec, end_sec), max(start_sec, end_sec)
        with self.conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT start_time, end_time, text
                FROM {self.config.segments_table}
                WHERE video_id = %s AND end_time >= %s AND start_time <= %s
                ORDER BY start_time ASC;
                """,
                (video_id, low, high),
            )
            return [(float(r[0]), float(r[1]), str(r[2])) for r in cur.fetchall()]

    def embedded_chunk_indexes(self, video_id: str) -> set[int]:
        """Chunk numbers of this video that already have embeddings stored."""
        with self.conn.cursor() as cur:
            cur.execute(
                """
                SELECT (e.cmetadata->>'chunk_index')::int
                FROM langchain_pg_embedding e
                JOIN langchain_pg_collection c ON e.collection_id = c.uuid
                WHERE c.name = %s AND e.cmetadata->>'video_id' = %s;
                """,
                (self.config.collection_name, video_id),
            )
            return {row[0] for row in cur.fetchall()}

    def add_chunks_batched(self, chunks: list[Document]) -> None:
        """Upload only the missing chunks to PGVector in batches with RPM cooldown."""
        if not chunks:
            return
        done = self.embedded_chunk_indexes(chunks[0].metadata["video_id"])
        pending = [c for c in chunks if c.metadata["chunk_index"] not in done]
        batch_size = self.config.embed_batch_size
        for i in range(0, len(pending), batch_size):
            if i > 0 and self.config.embed_cooldown_sec > 0:
                time.sleep(self.config.embed_cooldown_sec)
            batch = pending[i : i + batch_size]
            ids = [f"{c.metadata['video_id']}_{c.metadata['chunk_index']}" for c in batch]
            self.vector_store.add_documents(batch, ids=ids)
            print(f"Embedded {min(i + batch_size, len(pending))}/{len(pending)} chunks")

    def as_dense_retriever(self, video_id: str):
        """Return a PGVector retriever filtered to one `video_id`."""
        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": self.config.dense_k,
                "filter": {"video_id": video_id},
            },
        )

    def session_history_factory(self) -> Callable[[str], PostgresChatMessageHistory]:
        """Factory required by `RunnableWithMessageHistory`."""
        def _get_history(session_id: str) -> PostgresChatMessageHistory:
            return PostgresChatMessageHistory(
                self.config.chat_table,
                session_id,
                sync_connection=self.conn,
            )
        return _get_history

    def close(self) -> None:
        if not self.conn.closed:
            self.conn.close()

# Routing, Retrieval & Context Packing
class TimestampRouter:
    """Fast regex gate + structured LLM parser for timestamp-anchored queries."""

    TIMESTAMP_REGEX = re.compile(r"\b(?:\d{1,2}:\d{2}(?::\d{2})?|\d+\s*s)\b", re.IGNORECASE)

    def __init__(self, llm: ChatGoogleGenerativeAI) -> None:
        self._router_llm = llm.with_structured_output(TimestampRoute)

    def route(self, question: str) -> TimestampRoute:
        if not self.TIMESTAMP_REGEX.search(question):
            return TimestampRoute(mode="normal")

        tiny_prompt = (
            "Classify timestamp intent & convert times to seconds.\n"
            "- range: explain/summarize span [start to end]\n"
            "- point: question about concept/term at/near [time]\n"
            "- normal: not a video timestamp\n"
            f"Q: {question}"
        )
        return self._router_llm.invoke(tiny_prompt)

class HybridRerankRetriever:
    """Combines dense PGVector + BM25, reranks via FlashRank, and boosts time proximity."""

    def __init__(
        self,
        store: SupabaseRAGStore,
        chunks: list[Document],
        video_id: str,
        config: RAGConfig,
    ) -> None:
        self.config = config
        dense = store.as_dense_retriever(video_id=video_id)

        video_chunks = [c for c in chunks if c.metadata.get("video_id") == video_id] or chunks
        lexical = BM25Retriever.from_documents(video_chunks)
        lexical.k = config.bm25_k

        hybrid = EnsembleRetriever(
            retrievers=[dense, lexical],
            weights=list(config.hybrid_weights),
        )
        compressor = FlashrankRerank(model=config.rerank_model, top_n=config.rerank_top_n)
        self._retriever = ContextualCompressionRetriever(
            base_compressor=compressor,
            base_retriever=hybrid,
        )

    def retrieve(self, question: str, target_sec: Optional[float] = None) -> list[Document]:
        docs = self._retriever.invoke(question)
        if target_sec is not None:
            docs = self._apply_time_proximity_boost(docs, target_sec=target_sec)
        return docs

    def _apply_time_proximity_boost(self, docs: list[Document], target_sec: float) -> list[Document]:
        for doc in docs:
            start = float(doc.metadata.get("start_timestamp") or 0.0)
            end = float(doc.metadata.get("end_timestamp") or start)
            base_score = float(doc.metadata.get("relevance_score", 0.0))

            distance = (
                0.0
                if (start <= target_sec <= end)
                else min(abs(target_sec - start), abs(target_sec - end))
            )
            proximity = math.exp(-((distance / self.config.decay_window_sec) ** 2))
            doc.metadata["relevance_score"] = base_score + (self.config.boost_weight * proximity)
        return docs

class ContextPacker:
    """Filters low-score docs, merges overlapping spans, ranks, and enforces token budget."""

    def __init__(self, min_score: float = 0.05, max_context_tokens: int = 2500) -> None:
        self.min_score = min_score
        self.max_context_tokens = max_context_tokens

    def pack(self, docs: list[Document]) -> str:
        if not docs:
            return ""

        filtered = [
            d for d in docs if float(d.metadata.get("relevance_score", 1.0)) >= self.min_score
        ]
        if not filtered:
            return ""

        chrono = sorted(filtered, key=lambda d: int(d.metadata.get("start_index", 0)))
        merged_blocks: list[dict] = []

        first = chrono[0]
        curr = {
            "start": int(first.metadata.get("start_index", 0)),
            "end": int(first.metadata.get("end_index", len(first.page_content) - 1)),
            "text": first.page_content,
            "ts_start": first.metadata.get("start_timestamp"),
            "ts_end": first.metadata.get("end_timestamp"),
            "score": float(first.metadata.get("relevance_score", 0.0)),
        }

        for doc in chrono[1:]:
            nxt_start = int(doc.metadata.get("start_index", 0))
            nxt_end = int(doc.metadata.get("end_index", nxt_start + len(doc.page_content) - 1))
            nxt_text = doc.page_content
            nxt_score = float(doc.metadata.get("relevance_score", 0.0))

            if nxt_start <= curr["end"]:
                overlap_chars = (curr["end"] - nxt_start) + 1
                if overlap_chars < len(nxt_text):
                    curr["text"] += nxt_text[overlap_chars:]
                    curr["end"] = max(curr["end"], nxt_end)
                    curr["ts_end"] = doc.metadata.get("end_timestamp", curr["ts_end"])
                    curr["score"] = max(curr["score"], nxt_score)
            else:
                merged_blocks.append(curr)
                curr = {
                    "start": nxt_start,
                    "end": nxt_end,
                    "text": nxt_text,
                    "ts_start": doc.metadata.get("start_timestamp"),
                    "ts_end": doc.metadata.get("end_timestamp"),
                    "score": nxt_score,
                }

        merged_blocks.append(curr)

        ranked = sorted(merged_blocks, key=lambda b: b["score"], reverse=True)
        max_chars = self.max_context_tokens * 4
        used_chars = 0
        segments: list[str] = []

        for idx, block in enumerate(ranked, 1):
            seg = (
                f"[Excerpt #{idx} | Relevance: {block['score']:.2f} | "
                f"Time: {block['ts_start']}s - {block['ts_end']}s]\n{block['text']}"
            )
            if used_chars + len(seg) > max_chars and idx > 1:
                break
            segments.append(seg)
            used_chars += len(seg)

        return "\n\n---\n\n".join(segments)

    def pack_segments(self, rows: list[tuple[float, float, str]]) -> str:
        if not rows:
            return ""
        max_chars = self.max_context_tokens * 4
        lines: list[str] = []
        used_chars = 0
        for start_t, end_t, text in rows:
            line = f"[{start_t:.1f}s - {end_t:.1f}s] {text}"
            if used_chars + len(line) > max_chars and lines:
                break
            lines.append(line)
            used_chars += len(line)
        return "\n".join(lines)

# Conversational RAG Orchestrator
# Questions about the whole video, which similarity search handles badly
OVERVIEW_REGEX = re.compile(
    r"what(?:'s| is) (?:this|the) video(?: all)? about|what(?:'s| is) (?:this|it) about"
    r"|key takeaways|main (?:points|ideas?|topics?)|overview"
    r"|summar(?:y|ize|ise)(?: of)?(?: this| the)?(?: whole| entire)?(?: video| it)?\s*[?.!]*$",
    re.IGNORECASE,
)

class YouTubeRAGPipeline:
    """End-to-end coordinator for ingestion, routing, retrieval, and chat memory."""

    def __init__(self, config: Optional[RAGConfig] = None) -> None:
        load_dotenv()
        self.config = config or RAGConfig()

        # [EDIT] Adjust LLM/embedding models in RAGConfig if your API key uses different tags.
        self.llm = ChatGoogleGenerativeAI(
            model=self.config.llm_model,
            temperature=self.config.temperature,
        )
        self.embeddings = GoogleGenerativeAIEmbeddings(model=self.config.embedding_model)

        db_url = os.getenv("SUPABASE_DB_URL", "")
        self.store = SupabaseRAGStore(db_url=db_url, embeddings=self.embeddings, config=self.config)
        self.ingestor = YouTubeTranscriptIngestor(languages=self.config.languages)
        self.chunker = TimestampChunker(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        self.router = TimestampRouter(self.llm)
        self.packer = ContextPacker(
            min_score=self.config.min_relevance_score,
            max_context_tokens=self.config.max_context_tokens,
        )

        self._retrievers: dict[str, HybridRerankRetriever] = {}
        self._load_lock = threading.Lock()
        self._chunks: dict[str, list[Document]] = {}
        self._trimmer = trim_messages(
            max_tokens=self.config.history_window_messages,
            strategy="last",
            token_counter=len,
            include_system=False,  # System prompt lives in ChatPromptTemplate, not history
            start_on="human",
            allow_partial=False,
        )
        self._chat_chain = self._build_chat_chain()

    def index_video(self, video_id: str) -> list[Document]:
        """Fetch transcript, save raw segments, chunk with timestamps, and embed if needed."""
        bundle = self.ingestor.fetch(video_id)
        self.store.upsert_segments(bundle)

        chunks = self.chunker.chunk(bundle)
        self.store.add_chunks_batched(chunks)
        self._chunks[video_id] = chunks

        self._retrievers[video_id] = HybridRerankRetriever(
            store=self.store,
            chunks=chunks,
            video_id=video_id,
            config=self.config,
        )
        return chunks

    def load_video(self, video_id: str) -> None:
        """Index a video once per server run."""
        with self._load_lock:
            if video_id not in self._retrievers:
                self.index_video(video_id)

    def _overview_context(self, video_id: str, samples: int = 9) -> str:
        """Evenly spaced chunks from the start to the end of the video."""
        chunks = self._chunks[video_id]
        count = min(samples, len(chunks))
        picks = [chunks[round(i * (len(chunks) - 1) / max(count - 1, 1))] for i in range(count)]
        return "\n\n---\n\n".join(
            f"[Time: {c.metadata['start_timestamp']}s - {c.metadata['end_timestamp']}s]\n{c.page_content}"
            for c in picks
        )

    def _build_context(self, question: str, video_id: str) -> str:
        route = self.router.route(question)

        if route.mode == "range" and route.start_sec is not None and route.end_sec is not None:
            rows = self.store.fetch_segments_in_range(video_id, route.start_sec, route.end_sec)
            return self.packer.pack_segments(rows)

        if route.mode == "normal" and OVERVIEW_REGEX.search(question):
            return self._overview_context(video_id)

        retriever = self._retrievers.get(video_id)
        if retriever is None:
            raise RuntimeError(
                f"Video '{video_id}' is not indexed in memory for BM25/reranking. "
                "Call index_video() or attach_existing_chunks() first."
            )

        target_sec = route.start_sec if route.mode == "point" else None
        docs = retriever.retrieve(question, target_sec=target_sec)
        return self.packer.pack(docs)

    def _build_chat_chain(self) -> RunnableWithMessageHistory:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a precise assistant answering questions about a video transcript.\n\n"
                    "STRICT RULES:\n"
                    "1. Answer ONLY using facts explicitly stated in <transcript_context> or prior turns.\n"
                    "2. Do NOT use outside knowledge or assumptions.\n"
                    '3. If the context is insufficient, reply: "I don\'t know based on the provided transcript."\n'
                    "4. Include approximate timestamps when available.\n"
                    "5. If asked what the video is about, or for a summary or takeaways, summarize "
                    "the topics in <transcript_context>. This is not outside knowledge.\n"
                    "6. Reply in short, natural paragraphs. Use bullet points only if the user asks "
                    "for a list.\n\n"
                    "<transcript_context>\n{context}\n</transcript_context>",
                ),
                MessagesPlaceholder(variable_name="history"),
                ("human", "{question}"),
            ]
        )

        core_chain = (
            RunnablePassthrough.assign(
                context=lambda x: self._build_context(
                    question=x["question"],
                    video_id=x["video_id"],
                ),
                history=lambda x: self._trimmer.invoke(x["history"]),
            )
            | prompt
            | self.llm
            | StrOutputParser()
        )

        return RunnableWithMessageHistory(
            core_chain,
            self.store.session_history_factory(),
            input_messages_key="question",
            history_messages_key="history",
        )

    def ask(self, video_id: str, session_id: str, question: str) -> str:
        """Ask a question in a persisted chat session for a given video."""
        return self._chat_chain.invoke(
            {"question": question, "video_id": video_id},
            config={"configurable": {"session_id": session_id}},
        )

# API server
VIDEO_ID_REGEX = re.compile(r"(?:youtu\.be/|[?&]v=|/(?:shorts|embed|live)/)([\w-]{11})")

class FetchRequest(BaseModel):
    url: str

class ChatRequest(BaseModel):
    video_id: str
    session_id: str
    question: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipeline = YouTubeRAGPipeline()
    yield
    app.state.pipeline.store.close()

app = FastAPI(lifespan=lifespan)

@app.exception_handler(Exception)
def on_error(request: Request, exc: Exception) -> JSONResponse:
    message = f"{type(exc).__name__}: see the terminal for details."
    return JSONResponse({"detail": message}, status_code=500)

@app.get("/")
def home() -> FileResponse:
    return FileResponse(Path(__file__).with_name("index.html"))

@app.post("/api/fetch")
def fetch_video(req: FetchRequest) -> dict:
    match = VIDEO_ID_REGEX.search(req.url)
    if not match:
        raise HTTPException(422, "That is not a YouTube video link.")
    video_id = match.group(1)
    try:
        app.state.pipeline.load_video(video_id)
    except RuntimeError as exc:
        if not isinstance(exc.__cause__, YouTubeTranscriptApiException):
            raise
        reason = type(exc.__cause__).__name__
        raise HTTPException(422, f"No transcript available for this video ({reason}).") from exc
    return {"video_id": video_id}

@app.post("/api/chat")
def chat(req: ChatRequest) -> dict:
    pipeline = app.state.pipeline
    pipeline.load_video(req.video_id)  # reloads the retriever after a server restart
    session_id = str(uuid.uuid5(uuid.NAMESPACE_URL, req.session_id))  # history needs a UUID
    return {"answer": pipeline.ask(req.video_id, session_id, req.question)}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
