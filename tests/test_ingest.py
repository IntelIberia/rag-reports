import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fakes import minimal_pdf
from rag_reports import ingest


class IngestTests(unittest.TestCase):
    def test_unsupported_single_file_is_skipped(self):
        path = self.root / "image.png"
        path.write_bytes(b"not a text report")
        self.assertEqual(ingest.load(path), [])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_markdown_and_txt(self):
        (self.root / "q3.md").write_text("# Q3\n\nSales went up.", encoding="utf-8")
        (self.root / "sub").mkdir()
        (self.root / "sub" / "notes.txt").write_text("page one\fpage two\f", encoding="utf-8")
        (self.root / "image.png").write_bytes(b"\x89PNG")
        pages = ingest.load(self.root)
        self.assertEqual([(p.doc, p.page) for p in pages], [("q3.md", 1), ("sub/notes.txt", 1), ("sub/notes.txt", 2)])

    def test_hidden_folders_skipped(self):
        (self.root / ".rag-index").mkdir()
        (self.root / ".rag-index" / "x.md").write_text("secret", encoding="utf-8")
        (self.root / "ok.md").write_text("visible", encoding="utf-8")
        self.assertEqual([p.doc for p in ingest.load(self.root)], ["ok.md"])

    def test_single_file(self):
        f = self.root / "one.md"
        f.write_text("hello", encoding="utf-8")
        self.assertEqual(ingest.load(f)[0].doc, "one.md")

    @unittest.skipUnless(ingest.has_pypdf(), "pypdf not installed")
    def test_pdf_pages(self):
        (self.root / "report.pdf").write_bytes(minimal_pdf(["Revenue grew 4%.", "", "Costs were flat."]))
        pages = ingest.load(self.root)
        self.assertEqual([(p.doc, p.page) for p in pages], [("report.pdf", 1), ("report.pdf", 3)])
        self.assertIn("Revenue grew", pages[0].text)

    def test_pdf_skipped_without_pypdf(self):
        (self.root / "report.pdf").write_bytes(minimal_pdf(["x"]))
        (self.root / "a.md").write_text("a", encoding="utf-8")
        with mock.patch.object(ingest, "has_pypdf", return_value=False), mock.patch("sys.stderr") as err:
            pages = ingest.load(self.root)
        self.assertEqual([p.doc for p in pages], ["a.md"])
        self.assertIn("pypdf", "".join(c.args[0] for c in err.write.call_args_list))


if __name__ == "__main__":
    unittest.main()
