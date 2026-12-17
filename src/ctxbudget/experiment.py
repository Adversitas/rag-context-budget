"""Run the (strategy x budget) grid with a reader and write one JSON line per answer."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from .data import Example
from .metrics import clean_prediction, exact_match, f1_score
from .select import Scorer, TokenCounter, gold_para_recall, select, support_recall

UNBUDGETED = ["none", "full", "oracle-para", "oracle-sent"]
BUDGETED = ["random-para", "bm25-para", "e5-para", "bm25-sent", "e5-sent"]
BUDGETS = [64, 128, 256, 512]


def grid(
    strategies: Sequence[str] = tuple(BUDGETED), budgets: Sequence[int] = tuple(BUDGETS)
) -> list[tuple[str, int | None]]:
    cells: list[tuple[str, int | None]] = [(s, None) for s in UNBUDGETED]
    cells += [(s, b) for b in budgets for s in strategies]
    return cells


class CachedScorer:
    """Memoise a scorer: the same question/texts are scored once for every budget."""

    def __init__(self, scorer: Scorer):
        self.scorer = scorer
        self.cache: dict[tuple, list[float]] = {}

    def __call__(self, query: str, texts: Sequence[str]) -> list[float]:
        key = (query, tuple(texts))
        if key not in self.cache:
            self.cache[key] = self.scorer(query, texts)
        return self.cache[key]


def _key(qid: str, strategy: str, budget: int | None) -> str:
    return f"{qid}|{strategy}|{budget}"


def done_keys(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as f:
        return {
            _key(r["qid"], r["strategy"], r["budget"])
            for r in (json.loads(line) for line in f if line.strip())
        }


def score_row(ex: Example, sel, pred_text: str, count: TokenCounter, prompt_tokens: int) -> dict:
    pred = clean_prediction(pred_text)
    return {
        "qid": ex.qid,
        "qtype": ex.qtype,
        "strategy": sel.strategy,
        "budget": sel.budget,
        "context_tokens": count(sel.context) if sel.context else 0,
        "prompt_tokens": prompt_tokens,
        "support_recall": round(support_recall(ex, sel.keep), 4),
        "gold_para_recall": round(gold_para_recall(ex, sel.keep), 4),
        "pred": pred,
        "gold": ex.answer,
        "em": exact_match(pred, ex.answer),
        "f1": round(f1_score(pred, ex.answer), 4),
    }


def run_grid(
    examples: Sequence[Example],
    reader,
    scorers: dict[str, Scorer],
    out: str | Path,
    cells: Sequence[tuple[str, int | None]] | None = None,
    count: TokenCounter | None = None,
    log_every: int = 25,
) -> int:
    """Answer every (example, cell) not already in `out` (all cells of one question in one
    batched call); returns the number of new rows. Resumable."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cells = list(cells or grid())
    count = count or reader.count
    seen = done_keys(out)
    written = 0
    with out.open("a", encoding="utf-8") as f:
        for n, ex in enumerate(examples, 1):
            todo = [c for c in cells if _key(ex.qid, *c) not in seen]
            if todo:
                sels = [select(ex, s, b, count, scorers) for s, b in todo]
                outs = reader.answer_many([(s.context, ex.question) for s in sels])
                for sel, res in zip(sels, outs, strict=True):
                    row = score_row(ex, sel, res.text, count, res.prompt_tokens)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += 1
                f.flush()
            if log_every and n % log_every == 0:
                print(f"[{n}/{len(examples)}] rows written: {written}", flush=True)
    return written


def run_latency(
    examples: Sequence[Example],
    reader,
    scorers: dict[str, Scorer],
    out: str | Path,
    cells: Sequence[tuple[str, int | None]],
    warmup: int = 3,
) -> int:
    """Time single (unbatched) calls: latency depends on prompt length, so a few cells
    spanning the budgets are enough."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ex in examples[:warmup]:
        reader.answer("", ex.question)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for ex in examples:
            for strategy, budget in cells:
                sel = select(ex, strategy, budget, reader.count, scorers)
                res = reader.answer(sel.context, ex.question)
                f.write(
                    json.dumps(
                        {
                            "qid": ex.qid,
                            "strategy": strategy,
                            "budget": budget,
                            "prompt_tokens": res.prompt_tokens,
                            "latency_ms": round(res.latency_ms, 2),
                            "gen_tokens": len(reader.tok(res.text)["input_ids"]),
                        }
                    )
                    + "\n"
                )
                n += 1
    return n
