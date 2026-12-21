import asyncio
import io
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import ORJSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .answer import Answerer
from .cache import Cache, key
from .store import Store

ROOT = Path(__file__).parent.parent
S = {}


class EmbedBatcher:
    """Collects queries that arrive within a few ms of each other and embeds
    them in one forward pass. Under load this replaces N GIL-bound single
    encodes with one batched encode."""

    def __init__(self, emb, max_batch=64, wait_ms=4):
        self.emb, self.max, self.wait = emb, max_batch, wait_ms / 1000
        self.q = asyncio.Queue()
        self.task = asyncio.create_task(self._run())

    async def embed(self, text):
        fut = asyncio.get_running_loop().create_future()
        await self.q.put((text, fut))
        return await fut

    async def _run(self):
        while True:
            batch = [await self.q.get()]
            deadline = asyncio.get_running_loop().time() + self.wait
            while len(batch) < self.max:
                try:
                    batch.append(await asyncio.wait_for(self.q.get(), deadline - asyncio.get_running_loop().time()))
                except (asyncio.TimeoutError, ValueError):
                    break
            try:
                vecs = await asyncio.to_thread(self.emb.embed_documents, [t for t, _ in batch])
                for (_, f), v in zip(batch, vecs):
                    f.set_result(v)
            except Exception as e:
                for _, f in batch:
                    f.set_exception(e)


def read_text(name, data: bytes):
    if name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="ignore")


def ingest_folder(store, folder):
    n = 0
    for p in sorted(Path(folder).glob("*")):
        if p.suffix.lower() in (".txt", ".md", ".pdf"):
            n += store.add(read_text(p.name, p.read_bytes()), p.name)
    return n


@asynccontextmanager
async def lifespan(app):
    S["store"] = await asyncio.to_thread(Store)
    S["llm"], S["cache"] = Answerer(), Cache()
    S["batcher"] = EmbedBatcher(S["store"].emb)
    if not S["store"].chunks and (ROOT / "sample_docs").exists():
        await asyncio.to_thread(ingest_folder, S["store"], ROOT / "sample_docs")
    yield


app = FastAPI(title="Document Q&A", lifespan=lifespan, default_response_class=ORJSONResponse)


class Ask(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    k: int = Field(5, ge=1, le=20)
    mode: str = Field("hybrid", pattern="^(hybrid|vector|bm25)$")
    no_cache: bool = False


@app.post("/ask")
async def ask(req: Ask):
    t0 = time.perf_counter()
    ck = key(req.question, req.k, req.mode)
    if not req.no_cache and (hit := await S["cache"].get(ck)):
        hit["timing"] = {"total_ms": round((time.perf_counter() - t0) * 1000, 1)}
        return ORJSONResponse({**hit, "cached": True})  # returning a Response skips jsonable_encoder
    vec = await S["batcher"].embed(req.question) if req.mode != "bm25" else None
    chunks = await asyncio.to_thread(S["store"].search, req.question, req.k, req.mode, vec)
    t1 = time.perf_counter()
    text = await S["llm"].answer(req.question, chunks)
    t2 = time.perf_counter()
    out = {
        "answer": text, "mode": req.mode, "generator": S["llm"].mode,
        "sources": [{"n": i + 1, "source": c["source"], "chunk": c["n"], "text": c["text"]} for i, c in enumerate(chunks)],
    }
    await S["cache"].set(ck, out)
    out["timing"] = {"retrieve_ms": round((t1 - t0) * 1000, 1), "generate_ms": round((t2 - t1) * 1000, 1),
                     "total_ms": round((t2 - t0) * 1000, 1)}
    return ORJSONResponse({**out, "cached": False})


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    if not file.filename.lower().endswith((".txt", ".md", ".pdf")):
        raise HTTPException(415, "Only .txt, .md and .pdf are supported")
    text = read_text(file.filename, await file.read())
    if not text.strip():
        raise HTTPException(422, "No extractable text (scanned PDF?)")
    n = await asyncio.to_thread(S["store"].add, text, file.filename)
    await S["cache"].clear()  # answers may change once new material is indexed
    return {"source": file.filename, "chunks_added": n}


@app.post("/cache/clear")
async def cache_clear():
    await S["cache"].clear()
    return {"ok": True}


@app.get("/sources")
def sources():
    return {"sources": S["store"].sources(), "generator": S["llm"].mode, "cache": S["cache"].backend}


@app.get("/healthz")
def health():
    return {"ok": True, "chunks": len(S["store"].chunks)}


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
