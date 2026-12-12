
"""
Exp 17 - Gemini-powered RAG pipeline.

1. Retrieve relevant chunks from ChromaDB.
2. Fetch complete text from MongoDB.
3. Check retrieval relevance.
4. Build numbered source context.
5. Generate answers using Gemini.
6. Extract citations.
7. Log conversations in MongoDB.
"""

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import chromadb
from google import genai
from sentence_transformers import SentenceTransformer

from common.config import (
    GEMINI_API_KEY,
    CHAT_MODEL,
    CHROMA_COLLECTION,
    CHROMA_DIR,
    CHUNKS_COLLECTION,
    CONVERSATIONS_COLLECTION,
    EMBED_MODEL,
    MIN_SCORE,
    TOP_K,
    get_db
)

NOT_FOUND = "I’m not sure based on current HR policies."

MAX_CONTEXT_CHARS = 4000

# -------------------------------------------------
# 1. Initialize Gemini
# -------------------------------------------------

if not GEMINI_API_KEY:
    raise SystemExit(
        "GEMINI_API_KEY is empty. Check common/.env"
    )

llm = genai.Client(api_key=GEMINI_API_KEY)

# -------------------------------------------------
# 2. Load embedding model and databases
# -------------------------------------------------

model = SentenceTransformer(EMBED_MODEL)

client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

collection = client.get_collection(
    CHROMA_COLLECTION
)

db = get_db()

chunks_col = db[CHUNKS_COLLECTION]

conversations = db[CONVERSATIONS_COLLECTION]

# -------------------------------------------------
# 3. System prompt
# -------------------------------------------------

SYSTEM_PROMPT = f"""
You are an HR Support Assistant for ABC Inc.

Rules:
1. Answer ONLY using the numbered SOURCES.
2. Do not use outside knowledge.
3. Cite facts using source numbers such as [1] or [2].
4. If sources do not contain the answer, reply exactly:
   "{NOT_FOUND}"
5. Keep answers clear and short, at most 5 sentences.
"""

# -------------------------------------------------
# 4. Retrieve relevant documents
# -------------------------------------------------

def retrieve(question, k=TOP_K):

    q_vec = model.encode(
        question,
        normalize_embeddings=True
    )

    result = collection.query(
        query_embeddings=[q_vec.tolist()],
        n_results=k
    )

    ids = result["ids"][0]
    distances = result["distances"][0]

    docs = {
        d["_id"]: d
        for d in chunks_col.find({
            "_id": {"$in": ids}
        })
    }

    retrieved = []

    for cid, dist in zip(ids, distances):

        if cid not in docs:
            continue

        d = docs[cid]

        retrieved.append({
            "chunk_id": cid,
            "score": round(1 - dist, 3),
            "title": d["title"],
            "page": d["page"],
            "doc_id": d["doc_id"],
            "text": d["text"]
        })

    return retrieved

# -------------------------------------------------
# 5. Build numbered context
# -------------------------------------------------

def build_context(retrieved):

    sources = []
    seen = set()
    used_chars = 0

    for item in retrieved:

        if item["text"] in seen:
            continue

        if used_chars + len(item["text"]) > MAX_CONTEXT_CHARS:
            continue

        seen.add(item["text"])

        used_chars += len(item["text"])

        sources.append(item)

    context = "\n\n".join(
        f"[{n}] ({s['title']}, page {s['page']})\n{s['text']}"
        for n, s in enumerate(sources, start=1)
    )

    return context, sources

# -------------------------------------------------
# 6. Generate answer using Gemini
# -------------------------------------------------

def generate_answer(context, question):

    prompt = (
        SYSTEM_PROMPT
        + "\n\nSOURCES:\n"
        + context
        + "\n\nQUESTION:\n"
        + question
    )

    response = llm.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
        config={
            "temperature": 0
        }
    )

    reply = (response.text or "").strip()

    if not reply:
        return NOT_FOUND

    return reply

# -------------------------------------------------
# 7. Complete RAG pipeline
# -------------------------------------------------

def answer(question, k=TOP_K, session_id="default"):

    retrieved = retrieve(question, k)

    if (
        not retrieved
        or retrieved[0]["score"] < MIN_SCORE
    ):

        reply = NOT_FOUND
        sources = []
        citations = []
        refused = True

    else:

        context, sources = build_context(retrieved)

        if not sources:

            reply = NOT_FOUND
            citations = []
            refused = True

        else:

            reply = generate_answer(
                context,
                question
            )

            used = sorted({
                int(n)
                for n in re.findall(
                    r"\[(\d+)\]",
                    reply
                )
                if 0 < int(n) <= len(sources)
            })

            citations = [
                {
                    "n": n,
                    "title": sources[n - 1]["title"],
                    "page": sources[n - 1]["page"],
                    "chunk_id": sources[n - 1]["chunk_id"]
                }
                for n in used
            ]

            refused = NOT_FOUND in reply

    # -------------------------------------------------
    # 8. Save conversation in MongoDB
    # -------------------------------------------------

    conversations.insert_one({

        "session_id": session_id,

        "question": question,

        "answer": reply,

        "refused": refused,

        "chunk_ids": [
            r["chunk_id"]
            for r in retrieved
        ],

        "scores": [
            r["score"]
            for r in retrieved
        ],

        "citations": citations,

        "created_at": datetime.now(timezone.utc)

    })

    return {

        "question": question,

        "answer": reply,

        "refused": refused,

        "citations": citations,

        "retrieved": retrieved

    }
