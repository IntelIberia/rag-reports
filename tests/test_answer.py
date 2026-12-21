import unittest
from unittest import mock

from fakes import FakeServer, hash_embed
from rag_reports.answer import NOT_FOUND, ask_with_settings
from rag_reports.backends import Settings
from rag_reports.chunking import Chunk
from rag_reports.index import Index


CHUNKS = [
    Chunk("q3-report.pdf", 4, "Ransomware incidents reported by members fell from twelve to seven in the third quarter."),
    Chunk("q3-report.pdf", 5, "Phishing remained the most common initial access vector in the period."),
    Chunk("budget.md", 1, "The training budget for next year is eighteen thousand euros."),
]


class AnswerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.idx = Index.build(CHUNKS, lambda ts: [hash_embed(t) for t in ts], "fake-embed")

    def setUp(self):
        self.srv = FakeServer()
        self.s = Settings(backend="ollama", embed_model="fake-embed", chat_model="fake-chat", ollama_host=self.srv.url)

    def tearDown(self):
        self.srv.close()

    def ask(self, q, **kw):
        kw.setdefault("min_score", 0.2)
        return ask_with_settings(q, self.idx, self.s, k=3, **kw)

    def test_answer_with_citation(self):
        r = self.ask("How many ransomware incidents in the third quarter?")
        self.assertFalse(r.refused)
        self.assertEqual(r.citations, ["q3-report.pdf:4"])
        self.assertIn("[q3-report.pdf:4]", r.text)
        self.assertEqual(self.srv.paths(), ["/api/embeddings", "/api/chat"])
        prompt = self.srv.requests[-1][1]["messages"][-1]["content"]
        self.assertIn("[q3-report.pdf:4]\nRansomware", prompt)

    def test_unrelated_question_refused_without_calling_the_model(self):
        r = self.ask("Football club cup winners?")
        self.assertTrue(r.refused)
        self.assertEqual(r.text, NOT_FOUND)
        self.assertNotIn("/api/chat", self.srv.paths())
        self.assertIn("min_score", r.reason)

    def test_model_refusal_is_kept(self):
        self.srv.reply = lambda prompt: "Not found in the documents"
        r = self.ask("ransomware incidents members quarter")
        self.assertTrue(r.refused)

    def test_answer_without_citation_is_refused_in_strict_mode(self):
        self.srv.reply = lambda prompt: "Seven incidents."
        self.assertTrue(self.ask("ransomware incidents quarter").refused)
        r = self.ask("ransomware incidents quarter", strict=False)
        self.assertFalse(r.refused)
        self.assertEqual(r.text, "Seven incidents.")

    def test_invented_citation_is_refused(self):
        self.srv.reply = lambda prompt: "Seven [annual-report.pdf:99]."
        r = self.ask("ransomware incidents quarter")
        self.assertTrue(r.refused)
        self.assertIn("annual-report.pdf:99", r.reason)

    def test_mixed_citations_keep_the_valid_one(self):
        self.srv.reply = lambda prompt: "Seven [q3-report.pdf:4], mostly phishing [other.pdf:1]."
        r = self.ask("ransomware incidents quarter")
        self.assertFalse(r.refused)
        self.assertEqual(r.citations, ["q3-report.pdf:4"])
        self.assertIn("other.pdf:1", r.reason)
        self.assertNotIn("[other.pdf:1]", r.text)

    def test_bad_search_settings_fail_before_embedding(self):
        from rag_reports.answer import ask

        for k, score in ((0, 0.2), (-1, 0.2), (1, float("nan"))):
            embed = mock.Mock()
            with self.assertRaises(ValueError):
                ask("question", self.idx, embed, mock.Mock(), k=k, min_score=score)
            embed.assert_not_called()

    def test_embed_model_mismatch(self):
        self.s.embed_model = "nomic-embed-text"
        with self.assertRaises(ValueError):
            self.ask("anything")


class OpenAIBackendTests(unittest.TestCase):
    def test_openai_compatible_endpoints(self):
        srv = FakeServer()
        try:
            env = {"RAG_BACKEND": "openai", "OPENAI_BASE_URL": srv.url + "/v1", "OPENAI_API_KEY": "sk-test",
                   "RAG_EMBED_MODEL": "fake-embed"}
            with mock.patch.dict("os.environ", env):
                s = Settings.from_env()
            idx = Index.build(CHUNKS, lambda ts: [hash_embed(t) for t in ts], "fake-embed")
            r = ask_with_settings("training budget next year", idx, s, min_score=0.2)
            self.assertFalse(r.refused)
            self.assertEqual(r.citations, ["budget.md:1"])
            self.assertEqual(srv.paths(), ["/v1/embeddings", "/v1/chat/completions"])
            self.assertEqual(srv.requests[0][2].get("Authorization"), "Bearer sk-test")
        finally:
            srv.close()

    def test_batches_embeddings(self):
        from rag_reports.backends import embed

        srv = FakeServer()
        try:
            s = Settings(backend="openai", openai_base_url=srv.url + "/v1")
            vecs = embed([f"text {i}" for i in range(70)], s, batch=32)
            self.assertEqual(len(vecs), 70)
            self.assertEqual([len(b["input"]) for _, b, _ in srv.requests], [32, 32, 6])
        finally:
            srv.close()


if __name__ == "__main__":
    unittest.main()
