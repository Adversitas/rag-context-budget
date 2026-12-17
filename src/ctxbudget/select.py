"""Context-selection strategies under a token budget.

Every strategy returns the set of (title, sentence index) units it keeps; `render` turns that
set into the prompt context, always in the original paragraph and sentence order and with
each paragraph's title, so strategies differ only in *what* they keep.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from .data import Example

Unit = tuple[str, int]  # (paragraph title, sentence index)
TokenCounter = Callable[[str], int]
Scorer = Callable[[str, Sequence[str]], list[float]]

_WORD = re.compile(r"\w+", re.UNICODE)


def whitespace_tokens(text: str) -> int:
    return len(text.split())


def render(ex: Example, keep: set[Unit] | None = None) -> str:
    """Context string for the kept units (all units when `keep` is None)."""
    blocks = []
    for p in ex.paragraphs:
        sents = [s for i, s in enumerate(p.sentences) if keep is None or (p.title, i) in keep]
        if sents:
            blocks.append(f"{p.title}: {' '.join(sents)}")
    return "\n".join(blocks)


def para_units(ex: Example) -> list[list[Unit]]:
    return [[(p.title, i) for i in range(len(p.sentences))] for p in ex.paragraphs]


def sent_units(ex: Example) -> list[Unit]:
    return [(p.title, i) for p in ex.paragraphs for i in range(len(p.sentences))]


def para_text(ex: Example, k: int) -> str:
    p = ex.paragraphs[k]
    return f"{p.title}: {' '.join(p.sentences)}"


def sent_text(ex: Example, unit: Unit) -> str:
    title, i = unit
    p = next(p for p in ex.paragraphs if p.title == title)
    return f"{title}: {p.sentences[i]}"


def greedy_fill(
    ex: Example, ranked_groups: Sequence[Sequence[Unit]], budget: int, count: TokenCounter
) -> set[Unit]:
    """Add whole groups in rank order while the rendered context stays within `budget`.

    A group that would overflow is skipped (a later, shorter one may still fit).
    """
    keep: set[Unit] = set()
    for group in ranked_groups:
        trial = keep | set(group)
        if count(render(ex, trial)) <= budget:
            keep = trial
    return keep


def cut_fill(
    ex: Example, ranked_groups: Sequence[Sequence[Unit]], budget: int, count: TokenCounter
) -> set[Unit]:
    """Naive baseline: take groups in rank order, sentence by sentence, and stop at the
    first sentence that overflows (what "top-k, then truncate the prompt" does)."""
    keep: set[Unit] = set()
    for group in ranked_groups:
        for unit in group:
            trial = keep | {unit}
            if count(render(ex, trial)) > budget:
                return keep
            keep = trial
    return keep


def bm25_scorer(query: str, texts: Sequence[str]) -> list[float]:
    tok = [_WORD.findall(t.lower()) for t in texts]
    bm25 = BM25Okapi(tok)
    return [float(s) for s in bm25.get_scores(_WORD.findall(query.lower()))]


class E5Scorer:
    """Cosine similarity with multilingual-e5-small (`query:` / `passage:` prefixes)."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", device=None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)

    def __call__(self, query: str, texts: Sequence[str]) -> list[float]:
        q = self.model.encode([f"query: {query}"], normalize_embeddings=True)
        d = self.model.encode([f"passage: {t}" for t in texts], normalize_embeddings=True)
        return [float(x) for x in (d @ q[0])]


def _rank(scores: Sequence[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


@dataclass
class Selection:
    strategy: str
    budget: int | None
    keep: set[Unit]
    context: str


def select(
    ex: Example,
    strategy: str,
    budget: int | None,
    count: TokenCounter,
    scorers: dict[str, Scorer] | None = None,
    seed: int = 0,
) -> Selection:
    """Apply one strategy. Budgeted strategies need `budget`; `full` and `oracle-*` ignore it."""
    scorers = scorers or {}
    groups = para_units(ex)
    if strategy == "none":
        keep = set()
    elif strategy == "full":
        keep = set(sent_units(ex))
    elif strategy == "oracle-sent":
        keep = {u for u in ex.support if u in set(sent_units(ex))}
    elif strategy == "oracle-para":
        keep = {u for g in groups for u in g if u[0] in ex.gold_titles}
    else:
        if budget is None:
            raise ValueError(f"strategy {strategy!r} needs a budget")
        method, _, unit = strategy.partition("-")
        if method == "random":
            order = list(range(len(groups)))
            random.Random(f"{seed}-{ex.qid}").shuffle(order)
            ranked = [groups[i] for i in order]
            keep = greedy_fill(ex, ranked, budget, count)
        elif method in scorers:
            scorer = scorers[method]
            if unit in ("para", "para_cut"):
                texts = [para_text(ex, k) for k in range(len(groups))]
                ranked = [groups[i] for i in _rank(scorer(ex.question, texts))]
                fill = cut_fill if unit == "para_cut" else greedy_fill
                keep = fill(ex, ranked, budget, count)
            elif unit == "sent":
                units = sent_units(ex)
                texts = [sent_text(ex, u) for u in units]
                ranked = [[units[i]] for i in _rank(scorer(ex.question, texts))]
                keep = greedy_fill(ex, ranked, budget, count)
            else:
                raise ValueError(f"unknown unit in strategy {strategy!r}")
        else:
            raise ValueError(f"unknown strategy {strategy!r} (scorers: {sorted(scorers)})")
    return Selection(strategy, budget, keep, render(ex, keep))


def support_recall(ex: Example, keep: set[Unit]) -> float:
    """Share of the gold supporting sentences present in the kept context."""
    gold = set(ex.support)
    return len(gold & keep) / len(gold) if gold else 0.0


def gold_para_recall(ex: Example, keep: set[Unit]) -> float:
    titles = {t for t, _ in keep}
    gold = ex.gold_titles
    return len(gold & titles) / len(gold) if gold else 0.0
