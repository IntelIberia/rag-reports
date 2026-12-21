# rag-reports

I use this to ask questions about PDF, Markdown and text reports with a
local model. It indexes a folder, retrieves passages and checks the model's
`[document:page]` citations. I ask the model to reply **"Not found in the
documents."** when the passages don't answer the question; citation checks
cannot guarantee that an answer is correct.

It uses the standard library, with optional `pypdf` for PDFs and `numpy` for
vector maths. Ollama runs locally by default. An OpenAI-compatible backend
sends report text and questions to the API URL you configure.

## How it works

1. **Ingestion**: reads `.pdf` (page by page, with `pypdf`), `.md` and `.txt`.
   A `.txt` with form feeds (`\f`, what `pdftotext` produces) keeps its pages.
   If `pypdf` isn't installed, PDFs are skipped with a warning.
2. **Chunking**: by paragraph, up to `--max-chars` (1200) characters, carrying
   the last paragraph(s) over to the next chunk up to `--overlap` (200).
   Chunks never cross a page boundary, so a citation always points to one page.
3. **Embeddings**: Ollama `/api/embeddings` (default `nomic-embed-text`) or
   `/embeddings` on an OpenAI-compatible API.
4. **Index**: a folder with `chunks.json`, `vectors.npy` (or `vectors.json`
   without numpy) and `meta.json`. When you reindex, chunks whose text hasn't
   changed reuse their vector, so adding one report doesn't re-embed everything.
5. **Answer**: cosine search, top `k` passages. Three filters before an answer
   is accepted:
   - if no passage reaches `--min-score`, it refuses without calling the model;
   - the model is told to cite `[doc:page]` and to reply with the exact refusal
     sentence when the passages don't cover the question;
   - citations are checked against the passages actually sent. Invented ones
     are dropped, and an answer with no valid citation becomes a refusal
     (unless you pass `--lenient`).

## Install

```bash
pip install ".[all]"      # pypdf + numpy
ollama pull nomic-embed-text
ollama pull llama3.1:8b   # or whichever model you prefer
```

Python 3.9 or newer.

## Usage

```bash
rag-reports index examples/reports
rag-reports ask "How many ransomware cases were there in Q3?" --passages
rag-reports serve         # http://127.0.0.1:8765/
```

Example output (illustrative numbers; embeddings and model replies mocked).
The document and chunk counts come from `examples/reports`. Real model
scores, vector dimensions and answers will differ:

```
$ rag-reports index examples/reports --max-chars 400
2 documents, 2 pages, 4 chunks
index saved to .rag-index/ (0 chunks reused, dim 768, model nomic-embed-text)

$ rag-reports ask "How many ransomware cases were there in Q3?" --passages -k 3
Ransomware cases went down from twelve in Q2 to seven in Q3 [2026-q3-incidents.md:1].
Five of the seven started with stolen VPN credentials [2026-q3-incidents.md:1].

Passages:
 * 0.712  [2026-q3-incidents.md:1]  ## Overview We handled 41 security incidents in the quarter, compared with 37 in Q2. Most of them were low severity and closed within the sa...
 * 0.584  [2026-q3-incidents.md:1]  # Incident summary, Q3 2026 This is a made-up report to try the tool. None of the figures are real. ## Overview We handled 41 security incid...
 * 0.401  [2026-q3-incidents.md:1]  The median time to contain a ransomware case was 9 hours. ## Phishing Phishing remained the most common initial access vector, present in 18...

$ rag-reports ask "Who signed the report?"
Not found in the documents.

(the model said the passages don't answer it)
```

`*` marks passages that were sent to the model and whose page was cited
(here all three come from the same page). `ask` returns exit code 2 when it
refuses, which is handy in scripts. `--json` prints the answer, the citations
and the passages with their scores.

The web UI is a single page with no external assets: a box for the question,
the answer with clickable citations, and the retrieved passages underneath
(the cited ones are opened and marked). It follows the system's dark mode.

`rag-reports info` shows the index metadata and how many chunks each document has.

### Configuration

Environment variables, all optional:

| variable           | default                     |
|--------------------|-----------------------------|
| `RAG_BACKEND`      | `ollama` (or `openai`)      |
| `RAG_EMBED_MODEL`  | `nomic-embed-text`          |
| `RAG_CHAT_MODEL`   | `llama3.1:8b`               |
| `OLLAMA_HOST`      | `http://localhost:11434`    |
| `OPENAI_BASE_URL`  | `https://api.openai.com/v1` |
| `OPENAI_API_KEY`   | (empty)                     |

The same settings exist as flags (`--backend`, `--embed-model`,
`--chat-model`). If you query with a different embedding model from the one
the index was built with, it stops and tells you to change the setting or
rebuild the index.

## Limitations

- Scanned PDFs without a text layer come out empty. Run OCR first (for
  example `ocrmypdf`).
- Markdown and plain text files with no page breaks count as a single page,
  so their citations always say `:1`.
- Tables and multi-column layouts come out of `pypdf` in whatever order it
  manages, and that affects both retrieval and answers.
- Search is brute-force over every vector. It's fine for a few thousand
  chunks; for much larger collections you'd want a real vector store.
- `--min-score` depends on the embedding model. I start at 0.35, try a few
  questions with `--passages` and adjust it for the model and reports.
- Checking citations reduces invented answers but doesn't eliminate them: a
  model can cite the right page and still misread it. The passages are shown
  so you can check.
- The web UI has no authentication. It listens on 127.0.0.1 by default; don't
  expose it on a network without putting something in front of it.

## Tests

```bash
python3 -m unittest discover -s tests
```

The tests use deterministic embeddings, mocked HTTP responses and in-memory
web requests. They open no sockets and need no model server.

## License

MIT. See [LICENSE](LICENSE).
