"""Answer cache. Redis when REDIS_URL is set, otherwise an in-process TTL dict
(single worker only). Keys normalise whitespace/case so trivially different
phrasings of the same question still hit."""
import hashlib
import json
import os
import time


def key(q, k, mode):
    norm = " ".join(q.lower().split()).rstrip("?!. ")
    return "rag:" + hashlib.sha1(f"{norm}|{k}|{mode}".encode()).hexdigest()


class Cache:
    def __init__(self, ttl=3600):
        self.ttl, self.r, self.mem = ttl, None, {}
        url = os.getenv("REDIS_URL")
        if url:
            import redis.asyncio as redis
            self.r = redis.from_url(url)

    @property
    def backend(self):
        return "redis" if self.r else "memory"

    async def get(self, k):
        if self.r:
            v = await self.r.get(k)
            return json.loads(v) if v else None
        v = self.mem.get(k)
        if v and v[0] > time.time():
            return v[1]
        self.mem.pop(k, None)

    async def set(self, k, v):
        if self.r:
            await self.r.set(k, json.dumps(v), ex=self.ttl)
        else:
            if len(self.mem) > 5000:
                self.mem.pop(next(iter(self.mem)))
            self.mem[k] = (time.time() + self.ttl, v)

    async def clear(self):
        if self.r:
            async for k in self.r.scan_iter("rag:*"):
                await self.r.delete(k)
        self.mem.clear()
