"""On-disk vector index. Uses numpy if available, plain lists if not."""

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from .chunking import Chunk

try:
    import numpy as np
except ImportError:  # pragma: no cover - depends on the environment
    np = None


def _key(model: str, text: str) -> str:
    return hashlib.sha1(f"{model}\n{text}".encode("utf-8")).hexdigest()


def _unit(vec: Sequence[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


class Index:
    def __init__(self, chunks: List[Chunk], vectors, meta: dict):
        try:
            if len(vectors) != len(chunks):
                raise ValueError("expected one vector per chunk")
            dim = meta.get("dim", len(vectors[0]) if len(vectors) else 0)
            if any(len(v) != dim or not dim or any(not math.isfinite(x) for x in v) for v in vectors):
                raise ValueError("vectors must have a consistent dimension and finite values")
        except (TypeError, OverflowError):
            raise ValueError("invalid vector data") from None
        self.chunks = chunks
        self.meta = meta
        if np is not None:
            m = np.asarray(vectors, dtype=np.float32)
            if m.size:
                m /= np.linalg.norm(m, axis=1, keepdims=True).clip(min=1e-12)
            self.vectors = m
        else:
            self.vectors = [_unit(v) for v in vectors]

    def __len__(self):
        return len(self.chunks)

    @property
    def docs(self) -> List[str]:
        return sorted({c.doc for c in self.chunks})

    # -- build ---------------------------------------------------------------

    @classmethod
    def build(
        cls,
        chunks: List[Chunk],
        embed: Callable[[List[str]], List[List[float]]],
        model: str,
        previous: Optional["Index"] = None,
        progress: Optional[Callable[[int, int], None]] = None,
        batch: int = 16,
    ) -> "Index":
        """Embed the chunks, reusing vectors from `previous` when the text hasn't changed."""
        if batch <= 0:
            raise ValueError("batch must be positive")
        cache = {}
        if previous is not None and previous.meta.get("embed_model") == model:
            for c, v in zip(previous.chunks, previous._rows()):
                cache[_key(model, c.text)] = v
        vectors: List[Optional[List[float]]] = [cache.get(_key(model, c.text)) for c in chunks]
        todo = [i for i, v in enumerate(vectors) if v is None]
        for start in range(0, len(todo), batch):
            ids = todo[start:start + batch]
            embedded = embed([chunks[i].text for i in ids])
            if len(embedded) != len(ids):
                raise ValueError("expected one embedding per chunk")
            for i, vec in zip(ids, embedded):
                vectors[i] = vec
            if progress:
                progress(min(start + batch, len(todo)), len(todo))
        try:
            dim = len(vectors[0]) if vectors else 0
        except TypeError:
            raise ValueError("invalid vector data") from None
        meta = {
            "embed_model": model,
            "dim": dim,
            "count": len(chunks),
            "reused": len(chunks) - len(todo),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        return cls(chunks, vectors, meta)

    def _rows(self):
        if np is not None:
            return [row.tolist() for row in self.vectors]
        return self.vectors

    # -- search --------------------------------------------------------------

    def search(self, query_vec: Sequence[float], k: int = 5) -> List[Tuple[float, Chunk]]:
        if k <= 0:
            raise ValueError("k must be positive")
        if not self.chunks:
            return []
        if len(query_vec) != len(self.vectors[0]) or any(not math.isfinite(x) for x in query_vec):
            raise ValueError("query vector must match the index dimension and contain finite values")
        if np is not None:
            q = np.asarray(query_vec, dtype=np.float32)
            q /= max(float(np.linalg.norm(q)), 1e-12)
            scores = self.vectors @ q
            top = np.argsort(-scores)[:k]
            return [(float(scores[i]), self.chunks[i]) for i in top]
        q = _unit(query_vec)
        scored = [(sum(a * b for a, b in zip(q, v)), c) for v, c in zip(self.vectors, self.chunks)]
        scored.sort(key=lambda t: -t[0])
        return scored[:k]

    # -- disk ----------------------------------------------------------------

    def save(self, folder) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        names = ("chunks.json", "vectors.npy", "vectors.json", "meta.json")
        if any((folder / name).resolve().parent != folder.resolve() for name in names):
            raise ValueError("index files must stay inside the index folder")
        rows = [{"doc": c.doc, "page": c.page, "text": c.text} for c in self.chunks]
        (folder / "chunks.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        old = [folder / "vectors.npy", folder / "vectors.json"]
        if np is not None:
            np.save(folder / "vectors.npy", self.vectors)
            fmt = "npy"
        else:
            (folder / "vectors.json").write_text(json.dumps(self.vectors), encoding="utf-8")
            fmt = "json"
        for p in old:
            if p.suffix != "." + fmt and p.exists():
                p.unlink()
        meta = dict(self.meta, vector_format=fmt)
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, folder) -> "Index":
        folder = Path(folder)
        meta_path = folder / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"no index in {folder} (run 'rag-reports index' first)")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("index metadata must be an object")
        rows = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("index chunks must be a list")
        try:
            chunks = [Chunk(**r) for r in rows]
        except TypeError:
            raise ValueError("invalid index chunk") from None
        if any(not isinstance(c.doc, str) or type(c.page) is not int or c.page < 1 or not isinstance(c.text, str) for c in chunks):
            raise ValueError("invalid index chunk fields")
        if meta.get("vector_format") == "npy":
            if np is None:
                raise RuntimeError("this index was saved with numpy; install numpy or rebuild it")
            vectors = np.load(folder / "vectors.npy")
        else:
            vectors = json.loads((folder / "vectors.json").read_text(encoding="utf-8"))
        return cls(chunks, vectors, meta)
