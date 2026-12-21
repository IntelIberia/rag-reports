"""rag-reports index | ask | serve | info"""

import argparse
import json
import sys
import textwrap

from . import __version__, backends
from .answer import ask_with_settings
from .chunking import chunk_pages
from .index import Index
from .ingest import load

DEFAULT_INDEX = ".rag-index"


def _settings(a):
    return backends.Settings.from_env(
        backend=getattr(a, "backend", None),
        embed_model=getattr(a, "embed_model", None),
        chat_model=getattr(a, "chat_model", None),
    )


def cmd_index(a):
    s = _settings(a)
    pages = load(a.folder)
    if not pages:
        sys.exit(f"no readable documents in {a.folder}")
    chunks = chunk_pages(pages, a.max_chars, a.overlap)
    docs = sorted({p.doc for p in pages})
    print(f"{len(docs)} documents, {len(pages)} pages, {len(chunks)} chunks")

    previous = None
    if not a.rebuild:
        try:
            previous = Index.load(a.index)
        except (FileNotFoundError, RuntimeError):
            previous = None

    def progress(done, total):
        print(f"\r  embedding {done}/{total}", end="", file=sys.stderr, flush=True)

    try:
        idx = Index.build(chunks, lambda t: backends.embed(t, s), s.embed_model, previous, progress)
    except backends.BackendError as e:
        sys.exit(f"\nerror: {e}")
    if idx.meta["count"] - idx.meta["reused"]:
        print(file=sys.stderr)
    idx.save(a.index)
    print(f"index saved to {a.index}/ ({idx.meta['reused']} chunks reused, dim {idx.meta['dim']}, model {s.embed_model})")


def _print_answer(r, show_passages):
    print(textwrap.fill(r.text, 88, replace_whitespace=False) if "\n" not in r.text else r.text)
    if r.reason:
        print(f"\n({r.reason})")
    if show_passages:
        print("\nPassages:")
        for p in r.passages:
            mark = "*" if p.used and p.ref in r.citations else " "
            snippet = " ".join(p.text.split())[:140]
            print(f" {mark} {p.score:.3f}  [{p.ref}]  {snippet}...")


def cmd_ask(a):
    s = _settings(a)
    try:
        idx = Index.load(a.index)
        r = ask_with_settings(" ".join(a.question), idx, s, k=a.k, min_score=a.min_score, strict=not a.lenient)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        sys.exit(f"error: {e}")
    if a.json:
        print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2))
    else:
        _print_answer(r, a.passages)
    return 2 if r.refused else 0


def cmd_serve(a):
    from .web import make_server

    s = _settings(a)
    try:
        idx = Index.load(a.index)
    except (FileNotFoundError, RuntimeError) as e:
        sys.exit(f"error: {e}")
    srv = make_server(idx, lambda q: ask_with_settings(q, idx, s, k=a.k, min_score=a.min_score), a.host, a.port)
    host, port = srv.server_address[:2]
    print(f"http://{host}:{port}/  ({len(idx)} passages, chat model {s.chat_model}; Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


def cmd_info(a):
    try:
        idx = Index.load(a.index)
    except (FileNotFoundError, RuntimeError) as e:
        sys.exit(f"error: {e}")
    print(json.dumps(idx.meta, indent=2))
    counts = {}
    for c in idx.chunks:
        counts[c.doc] = counts.get(c.doc, 0) + 1
    for doc, n in sorted(counts.items()):
        print(f"  {n:>4}  {doc}")


def _common(p, chat=True):
    p.add_argument("--index", default=DEFAULT_INDEX, help=f"index folder (default {DEFAULT_INDEX})")
    p.add_argument("--backend", choices=["ollama", "openai"], help="overrides RAG_BACKEND")
    p.add_argument("--embed-model", help="overrides RAG_EMBED_MODEL")
    if chat:
        p.add_argument("--chat-model", help="overrides RAG_CHAT_MODEL")
        p.add_argument("-k", type=int, default=5, help="passages to retrieve")
        p.add_argument("--min-score", type=float, default=0.35, help="refuse if no passage scores above this")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="rag-reports", description="Question answering over your own reports, with citations.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="read a folder and build the index")
    p.add_argument("folder")
    p.add_argument("--max-chars", type=int, default=1200)
    p.add_argument("--overlap", type=int, default=200)
    p.add_argument("--rebuild", action="store_true", help="don't reuse vectors from the existing index")
    _common(p, chat=False)
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("ask", help="ask one question")
    p.add_argument("question", nargs="+")
    p.add_argument("--passages", action="store_true", help="also print the retrieved passages")
    p.add_argument("--json", action="store_true")
    p.add_argument("--lenient", action="store_true", help="keep answers even if they cite nothing")
    _common(p)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("serve", help="start the local web UI")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    _common(p)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("info", help="show what's in the index")
    p.add_argument("--index", default=DEFAULT_INDEX)
    p.set_defaults(func=cmd_info)

    a = ap.parse_args(argv)
    try:
        return a.func(a) or 0
    except (OSError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
