"""Chunk store with two indexes over the same chunks: Chroma (dense) and BM25
(sparse). Results are merged with reciprocal rank fusion."""
import json
import os
import re
import threading
from pathlib import Path

import numpy as np

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

DATA = Path(os.getenv("DATA_DIR", Path(__file__).parent.parent / "data"))
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
STOP = set("a an the of to in on for and or is are was were be by with as at from that this it its what which how why who when do does did can".split())


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


class MiniLM(Embeddings):
    """LangChain wrapper around all-MiniLM-L6-v2, run locally (no API key).

    Default backend is the ONNX export that Chroma ships: same model, same
    vectors (mean pooling + L2 norm), but no PyTorch, so the service fits in
    ~300 MB of RAM. EMBED_BACKEND=torch uses sentence-transformers instead."""

    def __init__(self, name=EMBED_MODEL, backend=os.getenv("EMBED_BACKEND", "onnx")):
        self.backend = backend
        if backend == "torch":
            from sentence_transformers import SentenceTransformer
            self.m = SentenceTransformer(name, device="cpu")
        else:
            self._onnx()

    def _onnx(self):
        # Chroma downloads and checks the ONNX export; we run it ourselves with a lean
        # session (no memory arena, one thread, pad to the longest text in the batch)
        # because Chroma's own runner pads every text to 256 tokens and peaks at ~800 MB.
        import onnxruntime as ort
        from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
        from tokenizers import Tokenizer
        ONNXMiniLM_L6_V2.DOWNLOAD_PATH = Path(os.getenv("ONNX_DIR", Path(__file__).parent.parent / ".onnx")) / "all-MiniLM-L6-v2"
        dl = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
        dl._download_model_if_not_exists()
        d = Path(dl.DOWNLOAD_PATH) / dl.EXTRACTED_FOLDER_NAME
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(256)
        self.tok.enable_padding(pad_id=0, pad_token="[PAD]")
        so = ort.SessionOptions()
        so.enable_cpu_mem_arena = False
        so.intra_op_num_threads = int(os.getenv("OMP_NUM_THREADS", 0) or 0)
        so.log_severity_level = 3
        self.m = ort.InferenceSession(str(d / "model.onnx"), so, providers=["CPUExecutionProvider"])

    def _encode(self, texts, batch=16):
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok.encode_batch(texts[i:i + batch])
            ids = np.array([e.ids for e in enc], np.int64)
            mask = np.array([e.attention_mask for e in enc], np.int64)
            h = self.m.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
            v = (h * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)  # mean pooling
            out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        return np.concatenate(out) if out else np.zeros((0, 384), np.float32)

    def embed_documents(self, texts):
        if self.backend == "torch":
            return self.m.encode(texts, batch_size=64, normalize_embeddings=True).tolist()
        return self._encode(list(texts)).tolist()

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def rrf(*rankings, k=60, weights=None):
    """Reciprocal rank fusion: score(d) = sum_i w_i / (k + rank_i(d))."""
    weights = weights or [1.0] * len(rankings)
    score = {}
    for w, ranking in zip(weights, rankings):
        for r, doc_id in enumerate(ranking):
            score[doc_id] = score.get(doc_id, 0.0) + w / (k + r + 1)
    return sorted(score, key=score.get, reverse=True)


class Store:
    def __init__(self, path=DATA, embeddings=None, chunk_size=800, overlap=120):
        self.path = Path(path); self.path.mkdir(parents=True, exist_ok=True)
        self.emb = embeddings or MiniLM()
        self.db = Chroma("chunks", embedding_function=self.emb, persist_directory=str(self.path / "chroma"),
                         collection_metadata={"hnsw:space": "cosine"})
        self.split = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
        self.meta_file = self.path / "chunks.jsonl"
        self.chunks = {}  # id -> {"text", "source", "n"}
        if self.meta_file.exists():
            for line in self.meta_file.read_text(encoding="utf-8").splitlines():
                c = json.loads(line); self.chunks[c["id"]] = c
        self.lock = threading.Lock()
        self._reindex()

    def _reindex(self):
        self.ids = list(self.chunks)
        self.bm25 = BM25Okapi([tokens(self.chunks[i]["text"]) for i in self.ids]) if self.ids else None

    def add(self, text, source, split=True):
        parts = self.split.split_text(text) if split else [text]
        new = []
        for n, t in enumerate(parts):
            cid = f"{source}#{n}"
            if cid not in self.chunks:
                new.append({"id": cid, "text": t, "source": source, "n": n})
        if not new:
            return 0
        with self.lock:
            for i in range(0, len(new), 512):
                b = new[i:i + 512]
                self.db.add_documents([Document(c["text"], metadata={"source": c["source"]}) for c in b], ids=[c["id"] for c in b])
            with self.meta_file.open("a", encoding="utf-8") as f:
                for c in new:
                    self.chunks[c["id"]] = c; f.write(json.dumps(c) + "\n")
            self._reindex()
        return len(new)

    def sources(self):
        out = {}
        for c in self.chunks.values():
            out[c["source"]] = out.get(c["source"], 0) + 1
        return out

    # ---- retrieval -------------------------------------------------------
    def vector(self, q, k=10, vec=None):
        vec = vec if vec is not None else self.emb.embed_query(q)
        return [d.id for d in self.db.similarity_search_by_vector(vec, k=k)]

    def keyword(self, q, k=10):
        if not self.bm25:
            return []
        s = self.bm25.get_scores(tokens(q))
        top = sorted(range(len(s)), key=s.__getitem__, reverse=True)[:k]
        return [self.ids[i] for i in top if s[i] != 0]  # idf goes negative on tiny corpora, so != 0 not > 0

    def hybrid(self, q, k=5, depth=30, w_bm25=1.0, w_vec=1.0, vec=None):
        return rrf(self.keyword(q, depth), self.vector(q, depth, vec), weights=[w_bm25, w_vec])[:k]

    def search(self, q, k=5, mode="hybrid", vec=None):
        if mode == "bm25":
            ids = self.keyword(q, k)
        else:
            ids = (self.hybrid if mode == "hybrid" else self.vector)(q, k=k, vec=vec)
        return [self.chunks[i] for i in ids if i in self.chunks]
