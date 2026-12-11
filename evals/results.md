| Configuration | hit@1 | hit@5 | section@5 | MRR@10 | time / query |
|---|---|---|---|---|---|
| BM25 keyword search | 49% | 74% | 76% | 0.59 | 4 ms |
| BM25 + contextual chunks | 66% | 85% | 90% | 0.76 | 4 ms |
| EmbeddingGemma vectors + contextual chunks | 81% | 96% | 96% | 0.87 | 112 ms |
| Hybrid (BM25 + vectors, RRF) + contextual chunks | 76% | 99% | 99% | 0.85 | 226 ms |
| Hybrid + contextual chunks + Claude Haiku reranker | 93% | 100% | 100% | 0.96 | 12.0 s |
| BM25 + contextual chunks + Claude Haiku reranker (no vectors) | 88% | 99% | 99% | 0.93 | 11.0 s |
