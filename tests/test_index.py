import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fakes import hash_embed
from rag_reports import index as index_mod
from rag_reports.chunking import Chunk
from rag_reports.index import Index


CHUNKS = [
    Chunk("energy.md", 1, "Electricity consumption in the data centre rose in winter."),
    Chunk("energy.md", 2, "Solar panels on the roof covered part of the summer demand."),
    Chunk("staff.md", 1, "Headcount stayed at forty two people across both offices."),
]


def fake_embed(texts):
    fake_embed.calls += len(texts)
    return [hash_embed(t) for t in texts]


class IndexTests(unittest.TestCase):
    def test_bad_vectors_are_rejected_in_both_implementations(self):
        for numpy in (index_mod.np, None):
            with mock.patch.object(index_mod, "np", numpy):
                for rows in ([], [[1.0]], [[1.0], [1.0, 2.0], [1.0]], [[float("nan")]] * 3, [[]] * 3, [["x"]] * 3, [1] * 3):
                    with self.subTest(rows=rows), self.assertRaises(ValueError):
                        Index.build(CHUNKS, lambda ts: rows, "fake")
                idx = Index.build(CHUNKS, fake_embed, "fake")
                for q in ([1.0], [float("inf")] * 256):
                    with self.assertRaises(ValueError):
                        idx.search(q)
                with self.assertRaises(ValueError):
                    idx.search(hash_embed("hi"), k=-1)
                with self.assertRaises(ValueError):
                    Index.build(CHUNKS, fake_embed, "fake", batch=0)

    def test_save_cannot_follow_symlink_outside_index(self):
        idx = Index.build(CHUNKS, fake_embed, "fake")
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "keep.json"
            target.write_text("keep", encoding="utf-8")
            folder = Path(d) / "index"
            folder.mkdir()
            (folder / "chunks.json").symlink_to(target)
            with self.assertRaises(ValueError):
                idx.save(folder)
            self.assertEqual(target.read_text(), "keep")

    def test_bad_index_files_are_rejected(self):
        idx = Index.build(CHUNKS, fake_embed, "fake")
        with tempfile.TemporaryDirectory() as d:
            for name, value in (("meta.json", []), ("chunks.json", {}), ("chunks.json", [None]),
                                ("chunks.json", [{"doc": "a", "page": "1", "text": "x"}])):
                idx.save(d)
                (Path(d) / name).write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaises(ValueError):
                    Index.load(d)

    def setUp(self):
        fake_embed.calls = 0

    def test_search_ranks_the_right_chunk_first(self):
        idx = Index.build(CHUNKS, fake_embed, "fake")
        top = idx.search(hash_embed("how many people headcount offices"), k=2)
        self.assertEqual(top[0][1].ref, "staff.md:1")
        self.assertGreater(top[0][0], top[1][0])

    def test_save_load_roundtrip(self):
        idx = Index.build(CHUNKS, fake_embed, "fake")
        with tempfile.TemporaryDirectory() as d:
            idx.save(d)
            again = Index.load(d)
        self.assertEqual(len(again), 3)
        self.assertEqual(again.meta["embed_model"], "fake")
        self.assertEqual(again.docs, ["energy.md", "staff.md"])
        q = hash_embed("solar panels roof")
        self.assertEqual(again.search(q, 1)[0][1].ref, idx.search(q, 1)[0][1].ref)

    def test_reuses_unchanged_vectors(self):
        first = Index.build(CHUNKS, fake_embed, "fake")
        fake_embed.calls = 0
        changed = CHUNKS[:2] + [Chunk("staff.md", 1, "Headcount went up to fifty.")]
        second = Index.build(changed, fake_embed, "fake", previous=first)
        self.assertEqual(fake_embed.calls, 1)
        self.assertEqual(second.meta["reused"], 2)
        # a different model means nothing can be reused
        fake_embed.calls = 0
        Index.build(changed, fake_embed, "other", previous=first)
        self.assertEqual(fake_embed.calls, 3)

    def test_pure_python_fallback(self):
        with mock.patch.object(index_mod, "np", None):
            idx = Index.build(CHUNKS, fake_embed, "fake")
            self.assertIsInstance(idx.vectors, list)
            with tempfile.TemporaryDirectory() as d:
                idx.save(d)
                again = Index.load(d)
                self.assertEqual(again.meta["vector_format"], "json")
            top = again.search(hash_embed("electricity winter data centre"), 1)
        self.assertEqual(top[0][1].ref, "energy.md:1")

    def test_missing_index(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                Index.load(d)


if __name__ == "__main__":
    unittest.main()
