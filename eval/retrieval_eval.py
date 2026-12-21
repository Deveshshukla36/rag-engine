"""Retrieval quality: BM25 vs dense vs hybrid on a BEIR-format dataset.

    python -m eval.retrieval_eval --data eval/datasets/scifact [--download scifact]

A BEIR folder has corpus.jsonl, queries.jsonl and qrels/test.tsv. --download
fetches the named dataset from the public BEIR mirror (scifact is ~2.7 MB).
Metrics are computed per query and averaged: nDCG@10, Recall@10, MRR@10.
"""
import argparse
import csv
import io
import json
import math
import time
import zipfile
from pathlib import Path

from rag.store import Store

BEIR = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"


def download(name, dest):
    import httpx
    data = httpx.get(BEIR.format(name), follow_redirects=True, timeout=120).content
    zipfile.ZipFile(io.BytesIO(data)).extractall(dest)


def load(d):
    d = Path(d)
    corpus = [json.loads(l) for l in open(d / "corpus.jsonl", encoding="utf-8")]
    queries = {q["_id"]: q["text"] for q in map(json.loads, open(d / "queries.jsonl", encoding="utf-8"))}
    qrels = {}
    with open(d / "qrels" / "test.tsv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(row["query-id"], set()).add(row["corpus-id"])
    return corpus, {q: queries[q] for q in qrels}, qrels


def metrics(ranked, rel, k=10):
    ranked = ranked[:k]
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked) if d in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(len(rel), k)))
    mrr = next((1 / (i + 1) for i, d in enumerate(ranked) if d in rel), 0.0)
    return dcg / idcg, len(set(ranked) & rel) / len(rel), mrr


def main(data, download_name=None, limit=None):
    data = Path(data)
    if download_name and not (data / "corpus.jsonl").exists():
        download(download_name, data.parent)
    corpus, queries, qrels = load(data)
    store = Store(data / "_index")
    if len(store.chunks) < len(corpus):
        t = time.time()
        for doc in corpus:  # one chunk per document: qrels are document-level
            store.add(f"{doc.get('title', '')}\n{doc['text']}".strip(), doc["_id"], split=False)
        print(f"indexed {len(corpus)} docs in {time.time() - t:.0f}s")
    doc_of = lambda cid: cid.rsplit("#", 1)[0]

    qs = list(queries.items())[:limit]
    print(f"{len(qs)} queries, {len(corpus)} docs\n")
    print(f"{'mode':8s} {'nDCG@10':>8s} {'R@10':>7s} {'MRR@10':>7s} {'ms/q':>6s}")
    res = {}
    for mode, fn in (("bm25", store.keyword), ("vector", store.vector), ("hybrid", store.hybrid)):
        t = time.perf_counter()
        m = [metrics([doc_of(i) for i in fn(q, k=10)], qrels[qid]) for qid, q in qs]
        ms = (time.perf_counter() - t) * 1000 / len(qs)
        res[mode] = [sum(x[j] for x in m) / len(m) for j in range(3)]
        print(f"{mode:8s} {res[mode][0]:8.3f} {res[mode][1]:7.3f} {res[mode][2]:7.3f} {ms:6.1f}")
    v, h = res["vector"][0], res["hybrid"][0]
    print(f"\nhybrid vs dense-only nDCG@10: {(h - v) / v:+.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="eval/datasets/scifact")
    ap.add_argument("--download")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    main(a.data, a.download, a.limit)
