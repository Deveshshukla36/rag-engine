import hashlib

import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

import rag.store as store_mod
from rag.answer import extractive
from rag.cache import key
from rag.store import Store, rrf, tokens


class HashEmb(Embeddings):
    """Deterministic bag-of-words embedding so tests don't load a model."""

    def _v(self, t):
        v = np.zeros(256)
        for w in tokens(t):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1
        return (v / (np.linalg.norm(v) or 1)).tolist()

    def embed_documents(self, texts):
        return [self._v(t) for t in texts]

    def embed_query(self, text):
        return self._v(text)


DOCS = {
    "kafka.md": "Kafka partitions are keyed by sensor id so each sensor stays on one replica.",
    "redis.md": "Redis caches repeated answers for one hour. Cache keys ignore case and whitespace.",
    "chroma.md": "ChromaDB stores dense vectors and returns nearest neighbours by cosine distance.",
}


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path, embeddings=HashEmb())
    for name, text in DOCS.items():
        s.add(text, name)
    return s


def test_rrf_rewards_agreement():
    assert rrf(["a", "b", "c"], ["b", "a", "d"])[:2] == ["a", "b"] or rrf(["a", "b", "c"], ["b", "a", "d"])[:2] == ["b", "a"]
    assert rrf(["x", "b"], ["y", "b"])[0] == "b"  # in both lists beats top of one list


def test_bm25_finds_exact_term(store):
    assert store.keyword("partitions keyed")[0].startswith("kafka.md")


def test_hybrid_returns_requested_k(store):
    assert len(store.search("cache answers", k=2)) == 2


def test_add_is_idempotent(store):
    assert store.add(DOCS["kafka.md"], "kafka.md") == 0


def test_store_reloads_from_disk(tmp_path):
    s = Store(tmp_path, embeddings=HashEmb()); s.add(DOCS["redis.md"], "redis.md")
    s2 = Store(tmp_path, embeddings=HashEmb())
    assert s2.keyword("cache")[0].startswith("redis.md")


def test_cache_key_normalises():
    assert key("  What is  Redis? ", 5, "hybrid") == key("what is redis", 5, "hybrid")
    assert key("what is redis", 5, "hybrid") != key("what is redis", 3, "hybrid")


def test_extractive_cites_passage():
    out = extractive("how long are answers cached", [{"text": DOCS["redis.md"], "source": "redis.md"}])
    assert "one hour" in out and "[1]" in out


def test_api_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(store_mod, "MiniLM", HashEmb)
    monkeypatch.setattr(store_mod, "DATA", tmp_path)
    monkeypatch.setattr(Store.__init__, "__defaults__", (tmp_path, None, 800, 120))
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.setenv("RAG_LLM", "off")
    from rag.api import app
    with TestClient(app) as c:
        r = c.post("/ingest", files={"file": ("kafka.md", DOCS["kafka.md"].encode())})
        assert r.json()["chunks_added"] == 1
        a = c.post("/ask", json={"question": "How are Kafka partitions keyed?"}).json()
        assert a["sources"][0]["source"] == "kafka.md" and not a["cached"]
        assert c.post("/ask", json={"question": "how are kafka partitions keyed"}).json()["cached"]
        assert c.post("/ingest", files={"file": ("x.exe", b"MZ")}).status_code == 415
        assert c.post("/ask", json={"question": "q", "mode": "nope"}).status_code == 422


class FakeRedis:
    def __init__(self): self.d = {}
    async def get(self, k): return self.d.get(k)
    async def set(self, k, v, ex=None): self.d[k] = v
    async def delete(self, k): self.d.pop(k, None)
    async def scan_iter(self, pat):
        for k in list(self.d):
            yield k


def test_cache_memory_and_redis_backends():
    import asyncio
    from rag.cache import Cache

    async def run(c):
        await c.set("rag:a", {"x": 1})
        assert await c.get("rag:a") == {"x": 1}
        await c.clear()
        assert await c.get("rag:a") is None
    mem = Cache(); asyncio.run(run(mem)); assert mem.backend == "memory"
    red = Cache(); red.r = FakeRedis(); asyncio.run(run(red)); assert red.backend == "redis"
    exp = Cache(ttl=-1); asyncio.run(exp.set("rag:b", 1)); assert asyncio.run(exp.get("rag:b")) is None


def test_llm_path_builds_numbered_context(monkeypatch):
    import asyncio
    from types import SimpleNamespace as NS
    from rag.answer import Answerer
    seen = {}

    async def create(**kw):
        seen.update(kw)
        return NS(stop_reason="end_turn", content=[NS(type="text", text="Keyed by sensor id [1].")])

    a = Answerer.__new__(Answerer)
    a.client = NS(beta=NS(messages=NS(create=create)))
    out = asyncio.run(a.answer("how are partitions keyed?", [{"text": DOCS["kafka.md"], "source": "kafka.md"}]))
    assert out == "Keyed by sensor id [1]." and a.mode.startswith("llm:")
    assert "[1] (kafka.md)" in seen["messages"][0]["content"]
    assert asyncio.run(a.answer("q", [])).startswith("Nothing")

    async def refuse(**kw):
        return NS(stop_reason="refusal", content=[])
    a.client = NS(beta=NS(messages=NS(create=refuse)))
    assert "declined" in asyncio.run(a.answer("q", [{"text": "t", "source": "s"}]))


def test_minilm_wrapper_both_backends(monkeypatch, tmp_path):
    """The wrapper's own logic, with the real models swapped for fakes."""
    import sys, types
    import numpy as np

    class Enc:
        def __init__(self, n):
            self.ids, self.attention_mask = [1] * n + [0] * (3 - n), [1] * n + [0] * (3 - n)

    class Tok:
        def encode_batch(self, texts):
            return [Enc(len(t)) for t in texts]

    class Sess:
        def run(self, _, feed):
            ids = feed["input_ids"]
            return [np.stack([np.ones((ids.shape[1], 2)) * (len(r) + 1) for r in ids])]

    monkeypatch.setattr(store_mod.MiniLM, "_onnx", lambda self: None)
    m = store_mod.MiniLM(backend="onnx")
    m.tok, m.m = Tok(), Sess()
    v = np.array(m.embed_documents(["ab", "abc", "a"]))
    assert v.shape == (3, 2) and np.allclose(np.linalg.norm(v, axis=1), 1)  # pooled + normalised
    assert m.embed_query("ab") == v[0].tolist()
    assert m._encode([]).shape == (0, 384)

    class FakeST:
        def __init__(self, name, device):
            pass

        def encode(self, x, **kw):
            return np.ones((len(x), 2)) if isinstance(x, list) else np.ones(2)

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(SentenceTransformer=FakeST))
    t = store_mod.MiniLM(backend="torch")
    assert t.embed_documents(["a", "b"]) == [[1.0, 1.0]] * 2 and t.embed_query("a") == [1.0, 1.0]


def test_onnx_loader_uses_lean_session(monkeypatch, tmp_path):
    import sys, types
    seen = {}

    class SO:
        pass

    class Downloader:
        DOWNLOAD_PATH, EXTRACTED_FOLDER_NAME = tmp_path, "onnx"

        def __init__(self, preferred_providers):
            pass

        def _download_model_if_not_exists(self):
            seen["downloaded"] = True

    class Tok:
        @staticmethod
        def from_file(path):
            seen["tok"] = path
            return Tok()

        def enable_truncation(self, n):
            seen["trunc"] = n

        def enable_padding(self, **kw):
            pass

    def session(path, so, providers):
        seen["arena"] = so.enable_cpu_mem_arena
        return "session"

    monkeypatch.setitem(sys.modules, "onnxruntime", types.SimpleNamespace(SessionOptions=SO, InferenceSession=session))
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=Tok))
    import chromadb.utils.embedding_functions as ef
    monkeypatch.setattr(ef, "ONNXMiniLM_L6_V2", Downloader)
    m = store_mod.MiniLM(backend="onnx")
    assert m.m == "session" and seen["downloaded"] and seen["arena"] is False and seen["trunc"] == 256
