# foodcode-rag

Retrieval-augmented generation over the **FDA Food Code 2022**. It combines contextual chunks, hybrid search (BM25 + EmbeddingGemma) and a Claude reranker, and it answers with citations or refuses. Each stage was kept or dropped based on an eval set.

**Live pipeline inspector:** https://alessandrotrimarco.github.io/foodcode-rag/. It replays real runs stage by stage and shows the eval results, and you can try the keyword stage in your browser.

![Pipeline inspector](docs/screenshot.png)

## Results

The eval set has 68 questions over 498 chunks. Claude Opus wrote each question from a sampled chunk, in the words a restaurant operator would use.

<!-- RESULTS -->
| Configuration | hit@1 | hit@5 | section@5 | MRR@10 | time / query |
|---|---|---|---|---|---|
| BM25 keyword search | 49% | 74% | 76% | 0.59 | 4 ms |
| BM25 + contextual chunks | 66% | 85% | 90% | 0.76 | 4 ms |
| EmbeddingGemma vectors + contextual chunks | 81% | 96% | 96% | 0.87 | 112 ms |
| Hybrid (BM25 + vectors, RRF) + contextual chunks | 76% | 99% | 99% | 0.85 | 226 ms |
| Hybrid + contextual chunks + Claude Haiku reranker | 93% | 100% | 100% | 0.96 | 12.0 s |
| BM25 + contextual chunks + Claude Haiku reranker (no vectors) | 88% | 99% | 99% | 0.93 | 11.0 s |
<!-- /RESULTS -->

- **hit@k:** the chunk the question came from is ranked first, or is in the top k.
- **section@5:** any part of the same Code section is in the top 5. Long sections are split into parts.
- **Contextual chunks** raise hit@1 from 49% to 66% with no change at query time.
- **The reranker** raises hit@1 from 76% to 93%. It costs about 11 s per query, almost all of it model latency.

## How a question flows

```mermaid
flowchart LR
  Q[question] --> B[BM25<br/>English stems]
  Q --> D[EmbeddingGemma<br/>vectors]
  B --> F[Reciprocal Rank Fusion<br/>top 20]
  D --> F
  F --> R[Claude Haiku<br/>listwise grades 0-3]
  R -->|grade ≥ 2| A[Answer model<br/>cites passages]
  R -->|nothing ≥ 2| N[“Not in the Code”]
```

**Index time:**

1. Parse the PDF into one chunk per Code section (§ 3-501.16 …) with its chapter › part › subpart path.
2. Claude Haiku reads each Part and writes one or two sentences of context per chunk.
3. Embed every chunk.

## Design decisions

1. **Chunk on the document's own structure.** The Food Code is already split into numbered sections, so a chunk is a section, not a fixed window. Long sections such as Definitions are split at enumerated items, and each part keeps its section number. The parser only accepts a section heading if it sorts after the previous one, so a cross-reference that happens to start a wrapped line cannot open a new section (see `tests/`).
2. **Contextual retrieval.** The Code is written in defined terms: "TIME/TEMPERATURE CONTROL FOR SAFETY FOOD", not "chili on the steam table". A short context written in an operator's words bridges that gap for both retrievers, and it is paid once, at index time.
3. **Hybrid retrieval with RRF.** BM25 catches exact strings such as 135°F, "shellstock" or "§ 3-501.17", and vectors catch paraphrases. Reciprocal Rank Fusion merges the two rankings without tuning score scales.
4. **A listwise LLM reranker instead of a local cross-encoder.** The reranker reads all 20 candidates in one call and grades each from 0 to 3. In a production sibling of this project, which runs on Spanish documents for a restaurant group, multilingual cross-encoders (bge-reranker-v2-m3, jina-reranker-v2) took 35–75 s per query on a laptop CPU. A small Claude model was faster and needs no GPU.
5. **Refuse instead of guessing.** Only passages graded 2 or 3 reach the answer model. If none qualify, the answer is a fixed "not in the Code" message, and the model is not called at all. Out-of-scope questions, such as a sourdough recipe, end there.
6. **Cheaper variants are measured too.** BM25 + contexts + reranker, with no embedding model, reaches 88% hit@1 without loading a 1.2 GB embedding model. That is the configuration the production sibling runs on a 2-vCPU server.
7. **One function, two runtimes.** `foodrag/llm.py` returns schema-validated JSON either from the Anthropic API (structured outputs, plus server-side refusal fallback on Opus and Sonnet) or from headless Claude Code (`claude -p` with no tools, no MCP servers and no user settings).

## Limits of the eval

- **The questions come from Claude.** Each question was written from the chunk it targets, and the chunk contexts were also written by Claude, so the set is likely easier than real traffic: hit@5 saturates near 100% once vectors are in. hit@1 and MRR are the metrics that still separate the configurations.
- **The set is small.** With 68 questions, one question is worth about 1.5 points, so the gaps between the top configurations are within noise.
- **Only retrieval is scored.** The answer step is not graded automatically yet. Grading it (citation correctness and faithfulness to the passages) is the next eval to add.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY=...                      # or: ant auth login
# or, with a Claude subscription instead of an API key:
export FOODRAG_BACKEND=claude-code

python -m foodrag build          # downloads the PDF (SHA-256 pinned), writes contexts, embeds
python -m foodrag search "how fast must cooked rice cool"
python -m foodrag ask "can a cook with diarrhea work if he stays away from food?"

python -m evals.run generate     # writes evals/questions.json (already committed)
python -m evals.run measure      # writes evals/results.md and results.json
python scripts/record_runs.py && python scripts/build_site.py   # refresh the static site
python -m pytest -q              # offline tests, no model calls
```

The index (`index/chunks.json` with contexts, plus the EmbeddingGemma matrix) is committed, so `search` and `ask` work without rebuilding.

## Layout

```
foodrag/corpus.py    PDF → sections → chunks (download with a pinned SHA-256)
foodrag/index.py     contextual retrieval, BM25, dense vectors, build and load
foodrag/search.py    retrieval, RRF, listwise reranker, cited answer or refusal
foodrag/llm.py       structured JSON from Claude: Anthropic API or Claude Code
evals/               question set, runner, results
site/                static pipeline inspector (GitHub Pages)
scripts/             record real runs for the site, copy data into it
tests/               offline tests: parser, BM25, reranker contract, refusal
```

## License

The code is MIT. The FDA Food Code is a U.S. federal government work and is in the public domain. This is a retrieval demo, not legal advice. Jurisdictions adopt the Food Code with their own amendments.
