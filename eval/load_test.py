"""Fire N concurrent /ask requests twice: once cold, once again so every one
hits the cache. Reports p50/p95/max wall time per request as the client saw it.

    python -m eval.load_test --url http://localhost:8001 --n 100
"""
import argparse
import asyncio
import time

import httpx

BASE = [
    "How does the detector score an event?", "Why are hourly thresholds better than a static threshold?",
    "How do I run the project without Docker?", "What problems were faced while building it?",
    "What does the gateway do?", "How is Kafka partitioned?", "What is the measured throughput?",
    "How can it be used in a bigger project?", "What improvements are planned?", "What does the dashboard show?",
    "How is the LSTM autoencoder used?", "What is the Isolation Forest input?", "How is latency measured?",
    "Why are scores clipped instead of dropped?", "What data does the simulator generate?",
    "How many detector replicas run by default?", "Where are alerts published?", "How are models trained?",
    "What is the alert precision?", "How does the producer compress time?", "What happens when a browser is slow?",
    "Which hours get the most false positives?", "How is the false positive reduction measured?",
    "What JSON format does the detector expect?", "What resume lines are suggested?",
]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


async def burst(client, qs):
    async def one(q, k):
        t = time.perf_counter()
        r = await client.post("/ask", json={"question": q, "k": k})
        r.raise_for_status()
        return (time.perf_counter() - t) * 1000, r.json()
    return await asyncio.gather(*(one(q, k) for q, k in qs))


async def main(url, n, gen):
    qs = [(BASE[i % len(BASE)], 3 + (i // len(BASE)) % 5) for i in range(n)]  # n distinct cache keys
    async with httpx.AsyncClient(base_url=url, timeout=120) as c:
        await c.post("/ask", json={"question": "warm up", "no_cache": True})
        await c.post("/cache/clear")
    for label in ("cold", "cached"):
        # fresh client per burst: reusing 100 pooled keep-alive sockets made the
        # second burst slower than the first on Windows, which measured the client
        async with httpx.AsyncClient(base_url=url, timeout=120, limits=httpx.Limits(max_connections=n)) as c:
            t = time.perf_counter()
            res = await burst(c, qs)
            wall = time.perf_counter() - t
            lat = [r[0] for r in res]
            hits = sum(r[1]["cached"] for r in res)
            srv = [r[1]["timing"]["total_ms"] for r in res]
            print(f"{label:7s} n={n} p50={pct(lat, .5):6.0f}ms p95={pct(lat, .95):6.0f}ms max={max(lat):6.0f}ms "
                  f"server p50={pct(srv, .5):.1f}ms cache_hits={hits} throughput={n / wall:.0f} req/s  ({res[0][1]['generator'] if not res[0][1]['cached'] else ''})")
            if label == "cold":
                cold = lat
    print(f"repeated-query p50 latency reduction: {1 - pct(lat, .5) / pct(cold, .5):.0%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8001")  # not "localhost": on Windows it tries ::1 first, +210 ms per connection
    ap.add_argument("--n", type=int, default=100)
    a = ap.parse_args()
    asyncio.run(main(a.url, a.n, None))
