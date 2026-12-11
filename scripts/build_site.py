"""Copies the index and the eval results into site/data for the static page (runs.json comes from record_runs.py)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
data = ROOT / "site" / "data"
data.mkdir(parents=True, exist_ok=True)
chunks = json.loads((ROOT / "index" / "chunks.json").read_text(encoding="utf8"))
keep = ("id", "section", "title", "path", "text", "context")
(data / "chunks.json").write_text(json.dumps([{k: c[k] for k in keep} for c in chunks], ensure_ascii=False, separators=(",", ":")), encoding="utf8")
res = json.loads((ROOT / "evals" / "results.json").read_text(encoding="utf8"))
for r in res["rows"]:
    r.pop("misses", None)
(data / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf8")
print(f"site/data: {len(chunks)} chunks, {len(res['rows'])} eval rows")
