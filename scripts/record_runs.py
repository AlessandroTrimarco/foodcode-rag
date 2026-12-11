"""Runs real questions through every stage and saves the traces the static site replays (site/data/runs.json)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from foodrag import search  # noqa: E402

QUESTIONS = [
    "How long can I keep a big pot of chili hot on the line, and at what temperature?",
    "We cooked a batch of rice for tomorrow. How fast does it have to cool down?",
    "Can a cook with diarrhea come to work if he stays away from the food?",
    "What temperature do we need to cook chicken to?",
    "Do I really need a separate sink just for washing hands?",
    "How many days can we keep opened deli meat in the walk-in?",
    "What is the best recipe for sourdough bread?",
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf8")
    s = search.Searcher()
    s.retrieve("warm up")
    ids = lambda lst: [s.chunks[i].id for i in lst]
    runs = []
    for q in QUESTIONS:
        tr = search.Trace(q)
        t0 = time.time()
        hits = s.search(q, 5, trace=tr)
        t1 = time.time()
        res = search.answer(q, hits)
        t2 = time.time()
        runs.append({"question": q, "bm25": ids(tr.bm25[:8]), "dense": ids(tr.dense[:8]), "fused": ids(tr.fused),
                     "reranked": [{"id": s.chunks[i].id, "relevance": g} for i, g in tr.reranked],
                     "answer": res["answer"], "sources": res["sources"],
                     "seconds": {"search": round(t1 - t0, 1), "answer": round(t2 - t1, 1)},
                     "models": {"rerank": search.RERANK_MODEL, "answer": search.ANSWER_MODEL}})
        print(f"{q[:60]}… {t1 - t0:.1f}s + {t2 - t1:.1f}s", file=sys.stderr)
    out = ROOT / "site" / "data" / "runs.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(runs, ensure_ascii=False, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
