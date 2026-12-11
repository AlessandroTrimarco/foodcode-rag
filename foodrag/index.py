"""Index build: contextual retrieval (Claude writes context per chunk), BM25 and dense vectors.

Everything is cached by content hash, so a rebuild only pays for chunks that changed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import llm
from .corpus import Chunk, load_chunks

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "index"
CACHE = ROOT / ".cache"
CONTEXT_MODEL = os.environ.get("FOODRAG_CONTEXT_MODEL", "claude-haiku-5-5")
DENSE_MODEL = os.environ.get("FOODRAG_DENSE", "google/embeddinggemma-300m")
THREADS = int(os.environ.get("FOODRAG_THREADS", "6"))

# ------------------------------------------------------------------ contextual retrieval

CONTEXT_SYSTEM = (
    "You write retrieval context for chunks of the FDA Food Code 2022. For each chunk, write 1-2 sentences that say "
    "which part of the Code it belongs to and what concrete question it answers (which food, temperature, time, "
    "equipment, person or situation), using the plain words a restaurant operator would search with. "
    "Do not restate the chunk and do not add facts that are not in it.")
CONTEXT_SCHEMA = {"type": "object", "properties": {"contexts": {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "string"}, "context": {"type": "string"}}, "required": ["id", "context"]}}}, "required": ["contexts"]}


def add_contexts(chunks: list[Chunk], batch: int = 20, workers: int = 4) -> None:
    CACHE.mkdir(exist_ok=True)
    cache_file = CACHE / "contexts.json"
    cache = json.loads(cache_file.read_text(encoding="utf8")) if cache_file.exists() else {}
    by_part: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_part.setdefault(c.part, []).append(c)
    jobs = []
    for part, items in by_part.items():
        todo = [c for c in items if c.id not in cache]
        # the surrounding document is the whole Part (e.g. 3-5), capped so a prompt stays small
        doc = "\n\n".join(f"[{c.heading()}]\n{c.text}" for c in items)[:60000]
        for i in range(0, len(todo), batch):
            jobs.append((part, doc, todo[i:i + batch]))
    lock = threading.Lock()

    def run(job):
        part, doc, items = job
        listing = "\n\n".join(f'<chunk id="{c.id}">\n{c.heading()}\n{c.text[:700]}\n</chunk>' for c in items)
        t0 = time.time()
        try:
            res = llm.complete_json(f'<document part="{part}">\n{doc}\n</document>\n\nChunks to situate:\n{listing}',
                                    CONTEXT_SCHEMA, CONTEXT_SYSTEM, CONTEXT_MODEL)
        except Exception as e:  # a failed batch stays uncached and is retried on the next build
            print(f"  context {part}: failed ({e})", file=sys.stderr)
            return
        with lock:
            for row in res["contexts"]:
                cache[row["id"]] = row["context"].strip()
            cache_file.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf8")
        print(f"  context {part}: {len(items)} chunks in {time.time() - t0:.0f}s", file=sys.stderr)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(run, jobs))
    for c in chunks:
        c.context = cache.get(c.id, "")


# ------------------------------------------------------------------ BM25 (English stems)

STOP = set("a an and are as at be by for from has have if in into is it its of on or that the their then there these they "
           "this to was were will with what when where which who how do does can may must should shall not no i we you my our".split())
_stemmer = None


def tokens(text: str) -> list[str]:
    global _stemmer
    if _stemmer is None:
        from py_rust_stemmers import SnowballStemmer
        _stemmer = SnowballStemmer("english")
    words = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", text.lower())
    return [w if any(ch.isdigit() for ch in w) else _stemmer.stem_word(w) for w in words if w not in STOP and len(w) > 1]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(tokens(d)) for d in docs]
        self.len = np.array([sum(t.values()) for t in self.tf], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(docs) else 0.0
        df = Counter(w for t in self.tf for w in t)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokens(query)
        s = np.zeros(len(self.tf), dtype=np.float32)
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            s[i] = sum(self.idf.get(w, 0) * tf[w] * (self.k1 + 1) / (tf[w] + norm) for w in q if w in tf)
        return s


# ------------------------------------------------------------------ dense vectors

def dense_model(name: str = DENSE_MODEL):
    from fastembed import TextEmbedding
    return TextEmbedding(name, cache_dir=str(CACHE / "models"), threads=THREADS)


def prefix(name: str, kind: str) -> str:
    if "embeddinggemma" in name:  # EmbeddingGemma's documented retrieval prompts
        return "task: search result | query: " if kind == "query" else "title: none | text: "
    return ""


def tag(name: str) -> str:
    return name.split("/")[-1]


def embed_chunks(chunks: list[Chunk], name: str) -> np.ndarray:
    cache_file = CACHE / f"vectors-{tag(name)}.npz"
    old = dict(np.load(cache_file)) if cache_file.exists() else {}
    key = lambda c: hashlib.sha1((name + c.for_index()).encode()).hexdigest()[:16]
    missing = [c for c in chunks if key(c) not in old]
    if missing:
        t0 = time.time()
        vecs = dense_model(name).embed([prefix(name, "passage") + c.for_index() for c in missing], batch_size=16)
        for c, v in zip(missing, vecs):
            old[key(c)] = np.asarray(v, dtype=np.float32)
        np.savez(cache_file, **old)
        print(f"  {tag(name)}: {len(missing)} new vectors in {time.time() - t0:.0f}s", file=sys.stderr)
    mat = np.stack([old[key(c)] for c in chunks])
    return mat / np.linalg.norm(mat, axis=1, keepdims=True)


# ------------------------------------------------------------------ build / load

def build(dense_models: list[str] | None = None) -> list[Chunk]:
    INDEX.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    chunks = load_chunks()
    print(f"{len(chunks)} chunks from {len({c.section for c in chunks})} Code sections", file=sys.stderr)
    add_contexts(chunks)
    missing = sum(1 for c in chunks if not c.context)
    if missing:
        print(f"  warning: {missing} chunks have no context yet (re-run build to retry)", file=sys.stderr)
    (INDEX / "chunks.json").write_text(json.dumps([asdict(c) for c in chunks], ensure_ascii=False, indent=0), encoding="utf8")
    for name in dense_models if dense_models is not None else [DENSE_MODEL]:
        np.save(INDEX / f"dense-{tag(name)}.npy", embed_chunks(chunks, name))
    return chunks


def load() -> list[Chunk]:
    return [Chunk(**d) for d in json.loads((INDEX / "chunks.json").read_text(encoding="utf8"))]
