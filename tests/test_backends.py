import io
import json
import unittest
from unittest import mock

import fakes  # puts src/ on the path
from rag_reports import backends, cli


class BackendTests(unittest.TestCase):
    def test_bad_json_and_timeout(self):
        for raw in (b"not json", b"[]"):
            with mock.patch("urllib.request.urlopen", return_value=io.BytesIO(raw)):
                with self.assertRaises(backends.BackendError):
                    backends.chat([], backends.Settings())
        with mock.patch("urllib.request.urlopen", side_effect=TimeoutError), self.assertRaises(backends.BackendError):
            backends.chat([], backends.Settings())

    def test_invalid_messages(self):
        for backend, data in (("ollama", {}), ("ollama", {"message": {"content": []}}), ("openai", {"choices": None})):
            with mock.patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(data).encode())):
                with self.assertRaises(backends.BackendError):
                    backends.chat([], backends.Settings(backend=backend))

    def test_invalid_embeddings(self):
        for data in ({"data": [None]}, {"data": [{"index": 2, "embedding": [1]}]},
                     {"data": [{"index": 0, "embedding": ["x"]}]},
                     {"data": [{"index": 0, "embedding": [float("nan")]}]}, {"data": {"x": 1}}):
            with mock.patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(data).encode())):
                with self.assertRaises(backends.BackendError):
                    backends.embed(["one"], backends.Settings(backend="openai"))
        with self.assertRaises(ValueError):
            backends.embed(["one"], backends.Settings(), batch=0)

    def test_reversed_embedding_indices_are_sorted(self):
        data = {"data": [{"index": 1, "embedding": [2]}, {"index": 0, "embedding": [1]}]}
        with mock.patch("urllib.request.urlopen", return_value=io.BytesIO(json.dumps(data).encode())):
            self.assertEqual(backends.embed(["a", "b"], backends.Settings(backend="openai")), [[1], [2]])

    def test_cli_reports_bad_environment_without_traceback(self):
        with mock.patch.dict("os.environ", {"RAG_BACKEND": "invalid"}), mock.patch("sys.stderr"):
            self.assertEqual(cli.main(["index", "examples/reports"]), 1)
