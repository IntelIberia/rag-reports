"""Embeddings and chat over HTTP: Ollama or an OpenAI-compatible API."""

import json
import math
import os
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import List


class BackendError(RuntimeError):
    pass


@dataclass
class Settings:
    backend: str = "ollama"  # ollama | openai
    embed_model: str = "nomic-embed-text"
    chat_model: str = "llama3.1:8b"
    ollama_host: str = "http://localhost:11434"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = field(default="", repr=False)
    timeout: float = 120.0

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        env = os.environ.get
        s = cls(
            backend=env("RAG_BACKEND", "ollama"),
            embed_model=env("RAG_EMBED_MODEL", "nomic-embed-text"),
            chat_model=env("RAG_CHAT_MODEL", "llama3.1:8b"),
            ollama_host=env("OLLAMA_HOST", "http://localhost:11434"),
            openai_base_url=env("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            openai_api_key=env("OPENAI_API_KEY", ""),
        )
        for k, v in overrides.items():
            if v is not None:
                setattr(s, k, v)
        if s.backend not in ("ollama", "openai"):
            raise ValueError(f"unknown backend: {s.backend}")
        return s


def _ssl_context(url):
    if not url.startswith("https://"):
        return None
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def _post(url: str, body: dict, settings: Settings) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), method="POST")
    req.add_header("Content-Type", "application/json")
    if settings.backend == "openai" and settings.openai_api_key:
        req.add_header("Authorization", f"Bearer {settings.openai_api_key}")
    try:
        with urllib.request.urlopen(req, timeout=settings.timeout, context=_ssl_context(url)) as r:
            data = json.loads(r.read().decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError
            return data
    except urllib.error.HTTPError as e:
        raise BackendError(f"HTTP {e.code} from {url}: {e.read().decode('utf-8', 'replace')[:300]}") from None
    except urllib.error.URLError as e:
        raise BackendError(f"could not reach {url}: {e.reason}") from None
    except TimeoutError:
        raise BackendError(f"timed out after {settings.timeout}s") from None
    except ValueError:
        raise BackendError("response was not a JSON object") from None


def _vector(vec):
    if not isinstance(vec, list) or not vec or any(
        type(x) not in (int, float) or not math.isfinite(x) for x in vec
    ):
        raise BackendError("response has an invalid embedding")
    return vec


def _content(message):
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise BackendError("response has no text content")
    return message["content"]


def embed(texts: List[str], settings: Settings, batch: int = 32) -> List[List[float]]:
    """One vector per text, in the same order."""
    if batch <= 0:
        raise ValueError("batch must be positive")
    if settings.backend == "ollama":
        url = settings.ollama_host.rstrip("/") + "/api/embeddings"
        out = []
        for t in texts:
            vec = _post(url, {"model": settings.embed_model, "prompt": t}, settings).get("embedding")
            if not vec:
                raise BackendError(f"Ollama returned no embedding (is '{settings.embed_model}' pulled?)")
            out.append(_vector(vec))
        return out

    url = settings.openai_base_url.rstrip("/") + "/embeddings"
    out = []
    for i in range(0, len(texts), batch):
        part = texts[i:i + batch]
        data = _post(url, {"model": settings.embed_model, "input": part}, settings).get("data") or []
        if not isinstance(data, list):
            raise BackendError("response has no embedding list")
        if len(data) != len(part):
            raise BackendError(f"expected {len(part)} embeddings, got {len(data)}")
        if any(not isinstance(d, dict) or type(d.get("index")) is not int for d in data) or sorted(d["index"] for d in data) != list(range(len(part))):
            raise BackendError("response has invalid embedding indices")
        out.extend(_vector(d.get("embedding")) for d in sorted(data, key=lambda d: d["index"]))
    return out


def chat(messages: List[dict], settings: Settings, temperature: float = 0.1) -> str:
    if settings.backend == "ollama":
        url = settings.ollama_host.rstrip("/") + "/api/chat"
        body = {"model": settings.chat_model, "messages": messages, "stream": False, "options": {"temperature": temperature}}
        return _content(_post(url, body, settings).get("message"))

    url = settings.openai_base_url.rstrip("/") + "/chat/completions"
    data = _post(url, {"model": settings.chat_model, "messages": messages, "temperature": temperature}, settings)
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise BackendError(f"unexpected response: {str(data)[:200]}") from None
    return _content(message)
