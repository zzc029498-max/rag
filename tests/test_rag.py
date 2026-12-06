import importlib.util
import tempfile
import unittest
from pathlib import Path

from rag_agent.core import Retriever, answer, build_index


class FakeModel:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0

    def chat(self, system, payload):
        self.calls += 1
        reply = next(self.responses)
        return reply(payload) if callable(reply) else reply


class FakeEmbedding:
    def embed(self, texts, model):
        return [[1., 0.] if "cat" in text else [0., 1.] for text in texts]


class RagTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.docs = self.root / "docs"
        self.docs.mkdir()
        self.db = self.root / "index.sqlite3"
        (self.docs / "a.md").write_text("BM25 uses keyword retrieval. Document retrieval supports course materials.", encoding="utf-8")
        (self.docs / "b.txt").write_text("RRF fuses two rankings. Vector semantic matching helps find synonyms.", encoding="utf-8")
        build_index(self.docs, self.db)
        self.retriever = Retriever(self.db)

    def tearDown(self):
        self.temp.cleanup()

    def test_chinese_and_english_retrieval(self):
        # Unicode escapes retain Chinese retrieval coverage in an English source file.
        chinese_text = "\u4e2d\u6587\u68c0\u7d22"
        (self.docs / "chinese.txt").write_text(chinese_text, encoding="utf-8")
        build_index(self.docs, self.db)
        self.retriever = Retriever(self.db)
        self.assertEqual(self.retriever.search(chinese_text, 1)[0]["source"], "chinese.txt")
        self.assertEqual(self.retriever.search("document retrieval", 1)[0]["source"], "a.md")
        self.assertEqual(self.retriever.search("RRF", 1)[0]["source"], "b.txt")
        self.assertEqual(self.retriever.search("xyznonexistent"), [])

    def test_reindex_updates_and_removes_deleted_documents(self):
        (self.docs / "b.txt").unlink()
        (self.docs / "a.md").write_text("replacement", encoding="utf-8")
        build_index(self.docs, self.db)
        retriever = Retriever(self.db)
        self.assertEqual(len(retriever.chunks), 1)
        self.assertEqual(retriever.search("BM25"), [])
        self.assertEqual(retriever.search("replacement")[0]["text"], "replacement")

    def test_empty_ingest_preserves_existing_index(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(ValueError):
            build_index(empty, self.db)
        self.assertEqual(len(Retriever(self.db).chunks), 2)

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            build_index(self.docs, self.db, size=10, overlap=10)

    def test_chunk_coverage_and_stable_ids(self):
        original = "abcdefghijk" * 10
        (self.docs / "long.txt").write_text(original)
        build_index(self.docs, self.db, size=20, overlap=5)
        chunks = sorted((c for c in Retriever(self.db).chunks if c.source == "long.txt"), key=lambda c: c.start)
        covered = set()
        for c in chunks:
            self.assertEqual(c.text, original[c.start:c.start + len(c.text)])
            covered.update(range(c.start, c.start + len(c.text)))
        self.assertEqual(covered, set(range(len(original))))
        ids = [c.id for c in Retriever(self.db).chunks]
        build_index(self.docs, self.db, size=20, overlap=5)
        self.assertEqual(ids, [c.id for c in Retriever(self.db).chunks])

    def test_agent_retrieves_missing_evidence_and_cites(self):
        model = FakeModel([
            {"sufficient": False, "queries": ["RRF"], "reason": "Missing the fusion method"},
            {"sufficient": True, "queries": []},
            lambda payload: {"abstain": False, "claims": [{"text": "RRF fuses rankings.",
                "citations": [next(e["id"] for e in payload["evidence"] if e["source"] == "b.txt")]}]},
        ])
        result = answer("BM25", self.retriever, model, k=1)
        self.assertEqual(result["status"], "answered")
        self.assertEqual({c["source"] for c in result["sources"]}, {"a.md", "b.txt"})
        self.assertIn("[2]", result["answer"])
        self.assertEqual(model.calls, 3)

    def test_invalid_citation_rejected(self):
        model = FakeModel([{"abstain": False, "claims": [{"text": "Fabricated claim", "citations": ["missing"]}]}])
        result = answer("BM25", self.retriever, model, mode="baseline")
        self.assertEqual(result["status"], "abstained")

    def test_no_evidence_abstains_without_generation(self):
        model = FakeModel([])
        result = answer("xyznonexistent", self.retriever, model, mode="baseline")
        self.assertEqual(result["status"], "abstained")
        self.assertEqual(model.calls, 0)

    def test_round_budget_and_duplicate_queries(self):
        model = FakeModel([{"sufficient": False, "queries": ["BM25", "BM25"]},
                           {"abstain": True, "claims": []}])
        result = answer("BM25", self.retriever, model, max_rounds=5)
        self.assertEqual(len([s for s in result["trace"] if s["step"] == "retrieve"]), 1)
        self.assertEqual(model.calls, 2)

    def test_planner_receives_remaining_query_budget(self):
        def review(payload):
            self.assertEqual(payload["max_follow_up_queries"], 1)
            return {"sufficient": False, "queries": ["RRF", "Vector"]}

        model = FakeModel([review, {"abstain": True, "claims": []}])
        result = answer("BM25", self.retriever, model, query_budget=2)
        queries = [step["query"] for step in result["trace"] if step["step"] == "retrieve"]
        self.assertEqual(queries, ["BM25", "RRF"])
        self.assertEqual(model.calls, 2)

    def test_dense_and_hybrid(self):
        (self.docs / "cat.txt").write_text("cat", encoding="utf-8")
        client = FakeEmbedding()
        build_index(self.docs, self.db, client=client, embedding_model="fake")
        retriever = Retriever(self.db, client)
        self.assertEqual(retriever.search("cat", 1, "dense")[0]["source"], "cat.txt")
        self.assertEqual(retriever.search("cat", 1, "hybrid")[0]["source"], "cat.txt")

    def test_dense_requires_vector_index(self):
        with self.assertRaises(ValueError):
            self.retriever.search("BM25", mode="dense")

    def test_extraction_is_not_presented_as_generated_answer(self):
        result = answer("BM25", self.retriever, mode="extract")
        self.assertEqual(result["status"], "evidence_only")
        self.assertNotIn("claims", result)

    @unittest.skipUnless(importlib.util.find_spec("pypdf"), "optional PDF dependency not installed")
    def test_pdf_text_extraction_preserves_page_number(self):
        from pypdf import PdfWriter
        from pypdf.generic import DictionaryObject, NameObject, DecodedStreamObject
        writer = PdfWriter()
        writer.add_blank_page(width=300, height=300)
        page = writer.add_blank_page(width=300, height=300)
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"):
            DictionaryObject({NameObject("/F1"): font})})
        content = DecodedStreamObject()
        content.set_data(b"BT /F1 12 Tf 20 200 Td (UniquePDFEvidence) Tj ET")
        page[NameObject("/Contents")] = content
        writer.write(self.docs / "sample.pdf")
        build_index(self.docs, self.db)
        hit = Retriever(self.db).search("UniquePDFEvidence", k=1)[0]
        self.assertEqual(hit["source"], "sample.pdf")
        self.assertEqual(hit["page"], 2)


if __name__ == "__main__":
    unittest.main()
