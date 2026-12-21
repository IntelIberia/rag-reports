import json
import unittest
from unittest import mock

from fakes import hash_embed, request
from rag_reports.answer import Answer, Passage
from rag_reports.chunking import Chunk
from rag_reports.index import Index
from rag_reports.web import make_server


class WebTests(unittest.TestCase):
    def test_bad_json_values(self):
        for data in ([], None, 42, "question"):
            self.assertEqual(self._post(data)[0], 400)
        self.assertEqual(request(self.handler, "/api/ask", "POST", b"{")[0], 400)

    def test_bad_content_length(self):
        for length, expected in (("oops", 400), ("-1", 400), ("16385", 413)):
            with self.subTest(length=length):
                self.assertEqual(request(self.handler, "/api/ask", "POST", headers={"Content-Length": length})[0], expected)

    @classmethod
    def setUpClass(cls):
        idx = Index.build([Chunk("a.md", 1, "alpha beta gamma")], lambda ts: [hash_embed(t) for t in ts], "fake")

        def fake_ask(q):
            return Answer(q, "Gamma [a.md:1].", False, ["a.md:1"], [Passage("a.md:1", "a.md", 1, 0.91, "alpha beta gamma")])

        with mock.patch("rag_reports.web.ThreadingHTTPServer") as server:
            make_server(idx, fake_ask, "127.0.0.1", 0)
        cls.handler = server.call_args.args[1]

    def _post(self, body):
        return request(self.handler, "/api/ask", "POST", json.dumps(body).encode())

    def test_page_has_no_external_assets(self):
        status, _, body = request(self.handler, "/")
        self.assertEqual(status, 200)
        html = body.decode()
        self.assertIn("<form", html)
        self.assertNotIn("http://", html)
        self.assertNotIn("https://", html)

    def test_status(self):
        status, _, body = request(self.handler, "/api/status")
        self.assertEqual(status, 200)
        s = json.loads(body)
        self.assertEqual(s["docs"], ["a.md"])
        self.assertEqual(s["chunks"], 1)

    def test_ask(self):
        status, _, body = self._post({"question": "what?"})
        self.assertEqual(status, 200)
        r = json.loads(body)
        self.assertEqual(r["citations"], ["a.md:1"])
        self.assertEqual(r["passages"][0]["ref"], "a.md:1")

    def test_empty_question(self):
        self.assertEqual(self._post({"question": "  "})[0], 400)


if __name__ == "__main__":
    unittest.main()
