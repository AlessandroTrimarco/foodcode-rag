"""Retrieval evals.

  python -m evals.run generate   Claude writes one operator-style question per sampled chunk (evals/questions.json)
  python -m evals.run measure    compares retrieval configurations (evals/results.md, evals/results.json)

Metrics, over the question set:
  hit@1, hit@5   the chunk the question was written from is ranked 1st / in the top 5
  section@5      any chunk of the same Code section is in the top 5 (long sections are split in parts)
  MRR@10         mean reciprocal rank of the source chunk, 0 if it is not in the top 10
"""
from __future__ import annotations

import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from foodrag import index, llm, search

HERE = Path(__file__).resolve().parent
QFILE = HERE / "questions.json"

QUESTION_SYSTEM = (
    "You are building an evaluation set for a search engine over the FDA Food Code 2022. For each chunk, write ONE question "
    "that a restaurant owner, chef or shift manager would actually ask and that this chunk answers. Use everyday words, "
    "not the Code's defined terms in capitals, and do not copy phrases from the chunk. 'answer' is the short answer per the "
    "chunk. Set useful=false if the chunk answers nothing a person would ask (a cross-reference list, a fragment).")
QUESTION_SCHEMA = {"type": "object", "properties": {"questions": {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "string"}, "question": {"type": "string"}, "answer": {"type": "string"}, "useful": {"type": "boolean"}},
    "required": ["id", "question", "answer", "useful"]}}}, "required": ["questions"]}


def generate(n: int = 70, seed: int = 7) -> None:
    chunks = [c for c in index.load() if len(c.text) > 250]
    sample = random.Random(seed).sample(chunks, n)
    out = []
    for i in range(0, len(sample), 14):
        batch = sample[i:i + 14]
        listing = "\n\n".join(f'<chunk id="{c.id}">\n{c.heading()}\n{c.text}\n</chunk>' for c in batch)
        res = llm.complete_json(listing, QUESTION_SCHEMA, QUESTION_SYSTEM, "claude-opus-5-5", effort="medium")
        ok = {c.id: c for c in batch}
        out += [{"id": q["id"], "section": ok[q["id"]].section, "question": q["question"], "answer": q["answer"]}
                for q in res["questions"] if q["useful"] and q["id"] in ok]
        print(f"{len(out)} questions", file=sys.stderr)
    QFILE.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf8")


G = index.DENSE_MODEL
H = search.RERANK_MODEL
CONFIGS = [
    ("bm25", "BM25 keyword search", dict(dense=G, rerank=None, use_context=False), dict(mode="bm25", rerank=False)),
    ("bm25+ctx", "BM25 + contextual chunks", dict(dense=G, rerank=None, use_context=True), dict(mode="bm25", rerank=False)),
    ("dense+ctx", "EmbeddingGemma vectors + contextual chunks", dict(dense=G, rerank=None, use_context=True), dict(mode="dense", rerank=False)),
    ("hybrid+ctx", "Hybrid (BM25 + vectors, RRF) + contextual chunks", dict(dense=G, rerank=None, use_context=True), dict(mode="hybrid", rerank=False)),
    ("hybrid+ctx+rerank", "Hybrid + contextual chunks + Claude Haiku reranker", dict(dense=G, rerank=H, use_context=True), dict(mode="hybrid", rerank=True)),
    ("bm25+ctx+rerank", "BM25 + contextual chunks + Claude Haiku reranker (no vectors)", dict(dense=G, rerank=H, use_context=True), dict(mode="bm25", rerank=True)),
]


def measure(only: list[str]) -> None:
    qs = json.loads(QFILE.read_text(encoding="utf8"))
    rows = json.loads((HERE / "results.json").read_text(encoding="utf8"))["rows"] if only and (HERE / "results.json").exists() else []
    for key, name, init, run in CONFIGS:
        if only and key not in only:
            continue
        s = search.Searcher(**init)
        s.retrieve("warm up", mode=run["mode"])  # loads models outside the timer

        def one(q):
            t = time.time()
            hits = s.search(q["question"], k=10, **run)
            ids = [h["id"] for h in hits]
            return {"rank": ids.index(q["id"]) + 1 if q["id"] in ids else None,
                    "section5": any(h["section"] == q["section"] for h in hits[:5]), "secs": time.time() - t}
        with ThreadPoolExecutor(4 if run["rerank"] else 1) as ex:
            res = list(ex.map(one, qs))
        n = len(res)
        row = {"key": key, "name": name,
               "hit1": sum(r["rank"] == 1 for r in res) / n,
               "hit5": sum(r["rank"] is not None and r["rank"] <= 5 for r in res) / n,
               "section5": sum(r["section5"] for r in res) / n,
               "mrr10": sum(1 / r["rank"] for r in res if r["rank"]) / n,
               "seconds": sum(r["secs"] for r in res) / n,
               "misses": [q["question"] for q, r in zip(qs, res) if not (r["rank"] and r["rank"] <= 5)]}
        rows = [r for r in rows if r["key"] != key] + [row]
        print(f"{name}: hit@5 {row['hit5']:.0%}  section@5 {row['section5']:.0%}  {row['seconds']:.2f}s", file=sys.stderr)
    order = [c[0] for c in CONFIGS]
    rows.sort(key=lambda r: order.index(r["key"]))
    (HERE / "results.json").write_text(json.dumps({"questions": len(qs), "chunks": len(index.load()), "rows": rows},
                                                  ensure_ascii=False, indent=1), encoding="utf8")
    md = ["| Configuration | hit@1 | hit@5 | section@5 | MRR@10 | time / query |", "|---|---|---|---|---|---|"]
    for r in rows:
        t = f"{r['seconds'] * 1000:.0f} ms" if r["seconds"] < 1 else f"{r['seconds']:.1f} s"
        md.append(f"| {r['name']} | {r['hit1']:.0%} | {r['hit5']:.0%} | {r['section5']:.0%} | {r['mrr10']:.2f} | {t} |")
    (HERE / "results.md").write_text("\n".join(md) + "\n", encoding="utf8")
    print("\n".join(md))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    {"generate": lambda: generate(), "measure": lambda: measure(sys.argv[2:])}[sys.argv[1]]()
