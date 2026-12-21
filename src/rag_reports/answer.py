"""Answer a question from the retrieved passages, with [doc:page] citations."""

import math
import re
from dataclasses import dataclass, field
from typing import Callable, List

from .chunking import Chunk
from .index import Index

NOT_FOUND = "Not found in the documents."

SYSTEM = f"""You answer questions using ONLY the numbered passages you are given.
Rules:
- After every sentence that uses a passage, cite it as [doc:page], copying the label exactly as it appears before the passage.
- Do not use outside knowledge. Do not guess.
- If the passages don't contain the answer, reply with exactly: {NOT_FOUND}
- Answer in the same language as the question. Be brief."""

CITATION = re.compile(r"\[([^\[\]]+?):(\d+)\]")


@dataclass
class Passage:
    ref: str
    doc: str
    page: int
    score: float
    text: str
    used: bool = False  # sent to the model (score >= min_score)


@dataclass
class Answer:
    question: str
    text: str
    refused: bool
    citations: List[str] = field(default_factory=list)
    passages: List[Passage] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "answer": self.text,
            "refused": self.refused,
            "reason": self.reason,
            "citations": self.citations,
            "passages": [p.__dict__ for p in self.passages],
        }


def build_prompt(question: str, hits: List[Chunk]) -> str:
    blocks = [f"[{c.ref}]\n{c.text}" for c in hits]
    return "Passages:\n\n" + "\n\n---\n\n".join(blocks) + f"\n\nQuestion: {question}"


def _is_refusal(text: str) -> bool:
    return text.strip().rstrip(".").lower() == NOT_FOUND.rstrip(".").lower()


def ask(
    question: str,
    index: Index,
    embed: Callable[[List[str]], List[List[float]]],
    chat: Callable[[List[dict]], str],
    k: int = 5,
    min_score: float = 0.35,
    strict: bool = True,
) -> Answer:
    """Retrieve, ask the model and check the citations.

    With `strict`, an answer that cites nothing valid is turned into a refusal.
    """
    question = question.strip()
    if not question:
        raise ValueError("empty question")
    if k <= 0 or not math.isfinite(min_score):
        raise ValueError("k must be positive and min_score must be finite")
    hits = index.search(embed([question])[0], k)
    passages = [Passage(c.ref, c.doc, c.page, round(s, 4), c.text, s >= min_score) for s, c in hits]
    good = [c for s, c in hits if s >= min_score]
    if not good:
        best = f"{hits[0][0]:.2f}" if hits else "n/a"
        return Answer(question, NOT_FOUND, True, [], passages, f"no passage above min_score (best {best})")

    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(question, good)}]
    text = (chat(messages) or "").strip()

    if _is_refusal(text) or not text:
        return Answer(question, NOT_FOUND, True, [], passages, "the model said the passages don't answer it")

    allowed = {c.ref for c in good}
    cited, invalid = [], []
    for doc, page in CITATION.findall(text):
        ref = f"{doc.strip()}:{page}"
        (cited if ref in allowed else invalid).append(ref)
    cited = list(dict.fromkeys(cited))

    if strict and not cited:
        why = "answer had no valid citation" + (f" (cited {', '.join(invalid)})" if invalid else "")
        return Answer(question, NOT_FOUND, True, [], passages, why)
    reason = f"ignored citations not in context: {', '.join(sorted(set(invalid)))}" if invalid else ""
    if invalid:
        text = CITATION.sub(lambda m: m.group(0) if f"{m[1].strip()}:{m[2]}" in allowed else "", text)
    return Answer(question, text, False, cited, passages, reason)


def ask_with_settings(question: str, index: Index, settings, **kw) -> Answer:
    from . import backends

    if index.meta.get("embed_model") not in (None, settings.embed_model):
        raise ValueError(
            f"index was built with '{index.meta['embed_model']}' but RAG_EMBED_MODEL is "
            f"'{settings.embed_model}'; rebuild it or change the setting"
        )
    return ask(
        question,
        index,
        lambda texts: backends.embed(texts, settings),
        lambda msgs: backends.chat(msgs, settings),
        **kw,
    )
