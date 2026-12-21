import unittest

import fakes  # noqa: F401  (puts src/ on the path)

from rag_reports.chunking import chunk_page
from rag_reports.ingest import Page


class ChunkingTests(unittest.TestCase):
    def test_limit_counts_separators_and_overlap(self):
        for overlap in (0, 9, 200):
            chunks = chunk_page(Page("a.txt", 1, "1234\n\n5678\n\n" + "x" * 10), 10, overlap)
            self.assertTrue(all(len(c.text) <= 10 for c in chunks))

    def test_long_sentence_preserves_order(self):
        text = "Hi. " + "x" * 25 + ". End."
        chunks = chunk_page(Page("a.txt", 1, text), 10, 0)
        self.assertEqual("".join(c.text for c in chunks).replace(" ", ""), text.replace(" ", ""))

    def test_bad_sizes_are_rejected(self):
        for size, overlap in ((0, 0), (-1, 0), (10, -1)):
            with self.assertRaises(ValueError):
                chunk_page(Page("a.txt", 1, "hello"), size, overlap)

    def test_short_page_is_one_chunk(self):
        chunks = chunk_page(Page("a.md", 1, "First paragraph.\n\nSecond one."))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "First paragraph.\n\nSecond one.")
        self.assertEqual(chunks[0].ref, "a.md:1")

    def test_overlap_carries_last_paragraph(self):
        paras = [f"Paragraph {i} " + "x" * 80 for i in range(10)]
        chunks = chunk_page(Page("a.md", 3, "\n\n".join(paras)), max_chars=300, overlap=120)
        self.assertGreater(len(chunks), 2)
        for prev, nxt in zip(chunks, chunks[1:]):
            self.assertEqual(prev.text.split("\n\n")[-1], nxt.text.split("\n\n")[0])
        self.assertTrue(all(c.page == 3 for c in chunks))

    def test_no_overlap(self):
        paras = [f"P{i} " + "y" * 90 for i in range(6)]
        chunks = chunk_page(Page("a.md", 1, "\n\n".join(paras)), max_chars=200, overlap=0)
        joined = "\n\n".join(c.text for c in chunks)
        self.assertEqual(joined, "\n\n".join(paras))

    def test_long_paragraph_is_split(self):
        text = " ".join(f"Sentence number {i} is here." for i in range(200))
        chunks = chunk_page(Page("a.txt", 1, text), max_chars=500, overlap=0)
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(len(c.text) <= 500 for c in chunks))

    def test_whitespace_collapsed(self):
        chunks = chunk_page(Page("a.txt", 1, "line one\nline   two\n\n\n\nnext"))
        self.assertEqual(chunks[0].text, "line one line two\n\nnext")


if __name__ == "__main__":
    unittest.main()
