"""Query time: BM25 + dense retrieval, Reciprocal Rank Fusion, a listwise Claude reranker, and a cited answer."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from . import index, llm

RERANK_MODEL = os.environ.get("FOODRAG_RERANK", "claude-haiku-5-5")
ANSWER_MODEL = os.environ.get("FOODRAG_ANSWER_MODEL", "claude-opus-5-5")
POOL = int(os.environ.get("FOODRAG_POOL", "20"))   # candidates the reranker reads
MIN_RELEVANCE = 2                                     # 0-3 scale: below this, the passage does not answer the question
RRF_K = 60

RERANK_SYSTEM = (
    "You rerank search results over the FDA Food Code 2022. For every passage <p>, grade how well it answers the "
    "question: 3 = answers it directly; 2 = contains part of the answer; 1 = same topic but does not answer it; "
    "0 = irrelevant. Grade every passage; judge only what the passage says.")
RERANK_SCHEMA = {"type": "object", "properties": {"grades": {"type": "array", "items": {"type": "object", "properties": {
    "n": {"type": "integer"}, "relevance": {"type": "integer"}}, "required": ["n", "relevance"]}}}, "required": ["grades"]}

ANSWER_SYSTEM = (
    "You answer questions about the FDA Food Code 2022 for restaurant operators. Use ONLY the numbered passages. "
    "Cite every requirement with its passage number like [2], and quote numbers (temperatures, times) exactly as written. "
    "Be brief; use steps or bullets when it helps. If the passages do not answer the question, say so plainly instead of "
    "filling the gap. The Food Code is a model code: mention that local adoption may differ only if the passages raise it.")
ANSWER_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}, "used": {"type": "array", "items": {"type": "integer"}}},
                 "required": ["answer", "used"]}
NOT_FOUND = "The Food Code passages I can search do not answer this. Check with your local regulatory authority."


@dataclass
class Trace:
    """Every stage of one query, so a UI can show why a passage won."""
    query: str
    bm25: list[int] = field(default_factory=list)
    dense: list[int] = field(default_factory=list)
    fused: list[int] = field(default_factory=list)
    reranked: list[tuple[int, int]] = field(default_factory=list)   # (chunk index, relevance 0-3)


class Searcher:
    def __init__(self, dense: str | None = index.DENSE_MODEL, rerank: str | None = RERANK_MODEL, use_context: bool = True):
        self.chunks = index.load()
        if not use_context:
            for c in self.chunks:
                c.context = ""
        self.texts = [c.for_index() for c in self.chunks]
        self.bm25 = index.BM25(self.texts)
        self.dense_name = dense
        self.dense = np.load(index.INDEX / f"dense-{index.tag(dense)}.npy") if dense else None
        self._model = None
        self.rerank_model = rerank

    def _query_vector(self, q: str) -> np.ndarray:
        if self._model is None:
            self._model = index.dense_model(self.dense_name)
        v = np.asarray(next(iter(self._model.query_embed(index.prefix(self.dense_name, "query") + q))), dtype=np.float32)
        return v / np.linalg.norm(v)

    def retrieve(self, q: str, mode: str = "hybrid", pool: int = POOL, trace: Trace | None = None) -> list[int]:
        lists = []
        if mode in ("bm25", "hybrid"):
            lst = [int(i) for i in np.argsort(-self.bm25.scores(q))[:100]]
            lists.append(lst)
            if trace: trace.bm25 = lst[:pool]
        if mode in ("dense", "hybrid"):
            lst = [int(i) for i in np.argsort(-(self.dense @ self._query_vector(q)))[:100]]
            lists.append(lst)
            if trace: trace.dense = lst[:pool]
        if len(lists) == 1:
            out = lists[0][:pool]
        else:
            fused: dict[int, float] = {}
            for lst in lists:
                for r, i in enumerate(lst):
                    fused[i] = fused.get(i, 0.0) + 1 / (RRF_K + r)
            out = [i for i, _ in sorted(fused.items(), key=lambda x: -x[1])[:pool]]
        if trace: trace.fused = out
        return out

    def rerank(self, q: str, cand: list[int]) -> list[tuple[int, int]]:
        listing = "\n\n".join(f'<p n="{n}">\n{self.chunks[i].heading()}\n{self.chunks[i].text[:1000]}\n</p>' for n, i in enumerate(cand))
        res = llm.complete_json(f"Question: {q}\n\n{listing}", RERANK_SCHEMA, RERANK_SYSTEM, self.rerank_model, timeout=180)
        grade = {}
        for g in res["grades"]:
            if 0 <= int(g["n"]) < len(cand):
                grade[int(g["n"])] = max(0, min(3, int(g["relevance"])))
        order = sorted(range(len(cand)), key=lambda n: (-grade.get(n, 0), n))  # ties keep the retrieval order
        return [(cand[n], grade.get(n, 0)) for n in order]

    def search(self, q: str, k: int = 5, mode: str = "hybrid", rerank: bool = True, trace: Trace | None = None) -> list[dict]:
        cand = self.retrieve(q, mode, trace=trace)
        if rerank and self.rerank_model:
            ranked = self.rerank(q, cand)
            if trace: trace.reranked = ranked
        else:
            ranked = [(i, None) for i in cand]
        return [{"id": self.chunks[i].id, "section": self.chunks[i].section, "title": self.chunks[i].title,
                 "path": self.chunks[i].path, "text": self.chunks[i].text, "relevance": g} for i, g in ranked[:k]]


def answer(q: str, hits: list[dict]) -> dict:
    good = [h for h in hits if h["relevance"] is None or h["relevance"] >= MIN_RELEVANCE]
    if not good:
        return {"answer": NOT_FOUND, "sources": []}
    passages = "\n\n".join(f"[{n}] § {h['section']} {h['title']}\n{h['text']}" for n, h in enumerate(good, 1))
    res = llm.complete_json(f"<passages>\n{passages}\n</passages>\n\nQuestion: {q}", ANSWER_SCHEMA, ANSWER_SYSTEM, ANSWER_MODEL)
    return {"answer": res["answer"], "sources": [{"n": n, "section": h["section"], "title": h["title"]} for n, h in enumerate(good, 1)]}
