"""Offline tests: parsing, BM25, fusion and the reranker contract. No network, no model calls."""
from foodrag import corpus, index, search


def test_sections_wrapped_titles_and_cross_references():
    lines = [
        "3-5  Limitation of Growth of Organisms of Public Health Concern",
        "3-501 Temperature and Time Control",
        "3-501.16  Time/Temperature Control for Safety Food, Hot and Cold",
        "Holding.",
        "(A) Except during preparation, cooking, or cooling, as specified under",
        "3-501.19 and ¶ (B), FOOD shall be maintained:",          # cross-reference at line start: not a heading
        "(1) At 57°C (135°F) or above; P or",
        "3-501.17  Ready-to-Eat, Time/Temperature Control for Safety Food, Date Marking.",
        "(A) Except when PACKAGED in a FOOD PROCESSING PLANT, refrigerated food shall be marked.",
        "3-401.11  Raw Animal Foods.",                              # sorts before the last section: ignored
    ]
    secs = corpus.parse_sections(lines)
    assert [s["section"] for s in secs] == ["3-501.16", "3-501.17"]
    assert secs[0]["title"] == "Time/Temperature Control for Safety Food, Hot and Cold Holding."
    assert secs[0]["chapter"] == "Chapter 3 Food"
    assert secs[0]["subpart"].startswith("3-501 ")
    assert any("3-501.19 and" in l for l in secs[0]["lines"])


def test_paragraphs_rejoin_wrapped_lines():
    paras = corpus.paragraphs(["(A) Food shall be", "cooled within 2 hours;", "(B) and then", "within 4 hours."])
    assert paras == ["(A) Food shall be cooled within 2 hours;", "(B) and then within 4 hours."]


def test_bm25_prefers_matching_stems():
    docs = ["Cooling cooked food from 57°C to 21°C within 2 hours", "Handwashing sinks and soap", "Pest control"]
    s = index.BM25(docs).scores("how fast do I have to cool soup")
    assert int(s.argmax()) == 0


def test_rerank_orders_by_grade_and_keeps_retrieval_order_on_ties(monkeypatch):
    sr = search.Searcher.__new__(search.Searcher)
    sr.chunks = [corpus.Chunk(str(i), f"1-101.1{i}", "t", "p", f"text {i}") for i in range(4)]
    sr.rerank_model = "claude-haiku-5-5"
    monkeypatch.setattr(search.llm, "complete_json", lambda *a, **k: {"grades": [
        {"n": 0, "relevance": 1}, {"n": 1, "relevance": 3}, {"n": 2, "relevance": 1}, {"n": 3, "relevance": 9}]})
    ranked = sr.rerank("q", [0, 1, 2, 3])
    assert ranked == [(1, 3), (3, 3), (0, 1), (2, 1)]   # 9 is clamped to 3; ties keep candidate order


def test_answer_refuses_without_relevant_passages(monkeypatch):
    called = []
    monkeypatch.setattr(search.llm, "complete_json", lambda *a, **k: called.append(1))
    res = search.answer("q", [{"relevance": 1, "section": "x", "title": "t", "text": "x"}])
    assert res["answer"] == search.NOT_FOUND and not called
