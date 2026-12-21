"""Turns retrieved chunks into an answer.

With Anthropic credentials: Claude writes the answer and cites chunks as [n].
Without: an extractive answer made of the best-matching sentences, so the
service still works offline and in CI.
"""
import os
import re

from .store import tokens

MODEL = os.getenv("LLM_MODEL", "claude-opus-5-5")
EFFORT = os.getenv("LLM_EFFORT", "low")
SYSTEM = (
    "Answer the question using only the numbered context passages. Cite passages inline as [n]. "
    "If the passages don't contain the answer, say so in one sentence. Keep it under 150 words."
)


def _has_credentials():
    if os.getenv("RAG_LLM", "auto") == "off":
        return False
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("RAG_LLM") == "on")


class Answerer:
    def __init__(self):
        self.client = None
        if _has_credentials():
            from anthropic import AsyncAnthropic
            self.client = AsyncAnthropic()

    @property
    def mode(self):
        return f"llm:{MODEL}" if self.client else "extractive"

    async def answer(self, q, chunks):
        if not chunks:
            return "Nothing in the indexed documents matches that question."
        if self.client:
            return await self._llm(q, chunks)
        return extractive(q, chunks)

    async def _llm(self, q, chunks):
        ctx = "\n\n".join(f"[{i + 1}] ({c['source']})\n{c['text']}" for i, c in enumerate(chunks))
        r = await self.client.beta.messages.create(
            model=MODEL, max_tokens=2000, system=SYSTEM,
            output_config={"effort": EFFORT},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default",
            messages=[{"role": "user", "content": f"<context>\n{ctx}\n</context>\n\nQuestion: {q}"}],
        )
        if r.stop_reason == "refusal":
            return "The model declined to answer this question."
        return "".join(b.text for b in r.content if b.type == "text").strip()


def extractive(q, chunks, n=3):
    qt = set(tokens(q))
    scored = []
    for i, c in enumerate(chunks):
        text = re.sub(r"```.*?```", " ", c["text"], flags=re.S)  # drop code blocks
        for s in re.split(r"(?<=[.!?])\s+|\n{2,}", text):
            s = " ".join(s.strip("#*|- ").split())
            letters = sum(ch.isalpha() or ch in " ,.'()" for ch in s) / max(len(s), 1)
            if not (40 < len(s) < 400) or letters < 0.88 or not s[0].isupper() or "`" in s:
                continue
            st = set(tokens(s))
            score = len(qt & st) / (1 + len(st)) ** 0.5  # normalised so long sentences don't win on size
            scored.append((score - 0.05 * i, i, s))  # prefer higher-ranked chunks on ties
    best = sorted(scored, reverse=True)[:n]
    if not best or best[0][0] <= 0:
        return chunks[0]["text"][:400] + " [1]"
    return " ".join(f"{s} [{i + 1}]" for _, i, s in sorted(best, key=lambda x: x[1]))
