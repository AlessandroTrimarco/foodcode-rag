"""The corpus: FDA Food Code 2022, Chapters 1-8, split into one chunk per Code section.

The Food Code is a U.S. federal government work (public domain). The PDF is downloaded on demand and
checked against a pinned SHA-256, so every run indexes exactly the same text.
"""
from __future__ import annotations

import hashlib
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

PDF_URL = "https://www.fda.gov/media/164194/download"
PDF_SHA256 = "aa523bbee8e4fd90a2b6eb9394943c724b74949c0046fa6e0f147a5348f6d93f"
PDF_PATH = Path(__file__).resolve().parent.parent / "corpus" / "food-code-2022.pdf"
FIRST_PAGE, LAST_PAGE = 22, 181  # 1-based, inclusive: Chapter 1 through the end of Chapter 8
MAX_CHARS = 1400

SECTION = re.compile(r"^(\d-\d{3}\.\d{2,3})(?:\s+(.*\S))?\s*$")
SUBPART = re.compile(r"^(\d-\d{3})\s+([A-Z].*\S)\s*$")
PART = re.compile(r"^(\d-\d)\s+([A-Z].*\S)\s*$")
PAGE_HEADER = re.compile(r"^(FDA Food Code 2022|Chapter \d\b.*)\s*$")  # running headers, page numbers, chapter titles
CHAPTERS = {1: "Purpose and Definitions", 2: "Management and Personnel", 3: "Food", 4: "Equipment, Utensils, and Linens",
            5: "Water, Plumbing, and Waste", 6: "Physical Facilities", 7: "Poisonous or Toxic Materials", 8: "Compliance and Enforcement"}
NEW_PARAGRAPH = re.compile(r'^(\((?:[A-Z]|\d{1,2}|[a-z]|[ivx]+)\)\s|"[A-Z])')


@dataclass
class Chunk:
    id: str
    section: str          # e.g. "3-501.16"
    title: str            # e.g. "Time/Temperature Control for Safety Food, Hot and Cold Holding."
    path: str             # e.g. "Chapter 3 Food › 3-5 Limitation of Growth… › 3-501 Temperature and Time Control"
    text: str
    part: str = ""        # e.g. "3-5": the unit given to the model as surrounding context
    context: str = ""     # 1-2 sentences written by Claude at index time (contextual retrieval)
    extra: dict = field(default_factory=dict)

    def heading(self) -> str:
        return f"§ {self.section} {self.title}".strip()

    def for_index(self) -> str:
        return f"{self.heading()}\n{self.path}\n{self.context}\n{self.text}".strip()


def download(path: Path = PDF_PATH) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(PDF_URL, headers={"User-Agent": "foodcode-rag (research demo)"})
        with urllib.request.urlopen(req, timeout=120) as r:
            path.write_bytes(r.read())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != PDF_SHA256:
        raise SystemExit(f"{path.name}: SHA-256 {digest} does not match the pinned edition. Delete it and re-run, "
                         "or update PDF_SHA256 if FDA republished the file.")
    return path


def page_lines(path: Path = PDF_PATH) -> list[str]:
    import pymupdf
    lines: list[str] = []
    with pymupdf.open(path) as doc:
        for pno in range(FIRST_PAGE - 1, LAST_PAGE):
            for raw in doc[pno].get_text().splitlines():
                line = raw.replace(" ", " ").rstrip()
                if not line.strip() or PAGE_HEADER.match(line):
                    continue
                lines.append(line.strip())
    return lines


def _key(section: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.split(r"[-.]", section))


def parse_sections(lines: list[str]) -> list[dict]:
    """Walks the lines once, tracking part › subpart, and cuts at each Code section heading.

    A section heading must sort after the previous one: a cross-reference that happens to start a wrapped
    line ("3-202.17 and 3-202.18 …") can never open a new section. The chapter comes from the section number.
    """
    part = subpart = ""
    sections: list[dict] = []
    cur: dict | None = None
    expect_title = title_may_continue = False
    for line in lines:
        if expect_title and cur is not None:
            cur["title"], expect_title = line, False
            title_may_continue = not line.endswith(".")
            continue
        if title_may_continue and cur is not None:
            title_may_continue = False
            # a heading wrapped over two lines: "…, Hot and Cold" + "Holding."
            if len(line) < 60 and line[:1].isupper() and line.endswith(".") and not NEW_PARAGRAPH.match(line) and " shall " not in line:
                cur["title"] += " " + line
                continue
        m = SECTION.match(line)
        if m and (not sections or _key(m[1]) > _key(sections[-1]["section"])) and (m[2] is None or m[2][0].isupper()):
            n = int(m[1][0])
            cur = {"section": m[1], "title": m[2] or "", "chapter": f"Chapter {n} {CHAPTERS[n]}", "part": part,
                   "subpart": subpart, "lines": []}
            sections.append(cur)
            expect_title = m[2] is None
            title_may_continue = bool(m[2]) and not m[2].endswith(".")
            continue
        if m := SUBPART.match(line):
            subpart = f"{m[1]} {m[2]}"
            continue
        if m := PART.match(line):
            part = f"{m[1]} {m[2]}"
            continue
        if cur is not None:
            cur["lines"].append(line)
    for s in sections:  # parts and subparts of another chapter (the chapter overview lists) never leak in
        if not s["part"].startswith(s["section"][:2]):
            s["part"] = ""
        if not s["subpart"].startswith(s["section"][:5]):
            s["subpart"] = ""
    return sections


def paragraphs(lines: list[str]) -> list[str]:
    """PDF text wraps every line; rebuild paragraphs at enumerated items ((A), (1), (a), (i)) and defined terms."""
    out: list[str] = []
    for line in lines:
        if not out or NEW_PARAGRAPH.match(line):
            out.append(line)
        else:
            out[-1] = (out[-1][:-1] if out[-1].endswith("-") and line[:1].islower() else out[-1] + " ") + line
    return out


def split_long(paras: list[str], limit: int = MAX_CHARS) -> list[str]:
    pieces, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) > limit:
            pieces.append(cur.strip())
            cur = ""
        cur += p + "\n"
    if cur.strip():
        pieces.append(cur.strip())
    return pieces


def load_chunks(path: Path | None = None) -> list[Chunk]:
    path = path or download()
    chunks: list[Chunk] = []
    for s in parse_sections(page_lines(path)):
        crumbs = " › ".join(x for x in (s["chapter"], s["part"], s["subpart"]) if x)
        pieces = split_long(paragraphs(s["lines"])) or [""]
        for i, piece in enumerate(pieces):
            title = s["title"] + (f" (part {i + 1} of {len(pieces)})" if len(pieces) > 1 else "")
            cid = hashlib.sha1(f"{s['section']}|{i}|{piece}".encode()).hexdigest()[:12]
            chunks.append(Chunk(cid, s["section"], title, crumbs, piece, part=s["part"].split(" ")[0]))
    return [c for c in chunks if len(c.text) > 30]
