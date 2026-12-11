"""python -m foodrag build | search "question" | ask "question" """
from __future__ import annotations

import argparse
import json
import sys

from . import index, search


def main() -> None:
    sys.stdout.reconfigure(encoding="utf8")
    ap = argparse.ArgumentParser(prog="foodrag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="download the Food Code, write context for each chunk, build the indexes")
    b.add_argument("--dense", nargs="*", help="embedding models (default: EmbeddingGemma); pass none to skip vectors")
    s = sub.add_parser("search", help="ranked passages as JSON")
    s.add_argument("question"); s.add_argument("-k", type=int, default=5)
    s.add_argument("--mode", default="hybrid", choices=["hybrid", "bm25", "dense"])
    s.add_argument("--no-rerank", action="store_true")
    a = sub.add_parser("ask", help="answer with citations")
    a.add_argument("question")
    args = ap.parse_args()

    if args.cmd == "build":
        index.build(args.dense)
    elif args.cmd == "search":
        hits = search.Searcher().search(args.question, args.k, args.mode, rerank=not args.no_rerank)
        print(json.dumps(hits, ensure_ascii=False, indent=1))
    else:
        hits = search.Searcher().search(args.question, 5)
        res = search.answer(args.question, hits)
        print(res["answer"])
        for s_ in res["sources"]:
            print(f"  [{s_['n']}] § {s_['section']} {s_['title']}")


if __name__ == "__main__":
    main()
