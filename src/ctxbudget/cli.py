"""Command-line entry point: `ctxbudget prepare | run | report | show`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _prepare(a: argparse.Namespace) -> None:
    from .data import sample_hotpot, write_jsonl

    examples = sample_hotpot(a.n, seed=a.seed)
    write_jsonl(examples, a.out)
    print(f"wrote {len(examples)} examples to {a.out}")


def _run(a: argparse.Namespace) -> None:
    from .data import read_jsonl
    from .experiment import BUDGETED, BUDGETS, CachedScorer, grid, run_grid
    from .reader import QwenReader
    from .select import E5Scorer, bm25_scorer

    examples = read_jsonl(a.data)[: a.limit or None]
    reader = QwenReader(a.model)
    scorers = {"bm25": CachedScorer(bm25_scorer), "e5": CachedScorer(E5Scorer(device="cuda"))}
    strategies = a.strategies.split(",") if a.strategies else BUDGETED
    budgets = [int(b) for b in a.budgets.split(",")] if a.budgets else BUDGETS
    cells = grid(strategies, budgets)
    n = run_grid(examples, reader, scorers, a.out, cells=cells)
    print(f"done: {n} new rows in {a.out}")


def _latency(a: argparse.Namespace) -> None:
    from .data import read_jsonl
    from .experiment import CachedScorer, run_latency
    from .reader import QwenReader
    from .select import E5Scorer, bm25_scorer

    examples = read_jsonl(a.data)[: a.limit]
    reader = QwenReader(a.model)
    scorers = {"bm25": CachedScorer(bm25_scorer), "e5": CachedScorer(E5Scorer(device="cuda"))}
    cells = [("none", None), ("full", None), ("oracle-sent", None)]
    cells += [("e5-sent", b) for b in (64, 128, 256, 512)]
    n = run_latency(examples, reader, scorers, a.out, cells)
    print(f"done: {n} timed calls in {a.out}")


def _report(a: argparse.Namespace) -> None:
    from .report import (
        by_type,
        latency_p50,
        load_rows,
        markdown_table,
        smallest_budget_within,
        summarize,
    )

    rows = load_rows(a.runs)
    summary = summarize(rows)
    lat = latency_p50(a.latency)
    md = markdown_table(summary, lat)
    best = smallest_budget_within(summary, tol=a.tol)
    types = by_type(
        rows, [("full", None), ("e5-sent", 256), ("e5-para", 256), ("oracle-sent", None)]
    )
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "summary": summary,
                "smallest_budget_within_tol": best,
                "by_type": types,
                "latency": [
                    {"strategy": k[0], "budget": k[1], **v}
                    for k, v in sorted(lat.items(), key=lambda kv: (kv[0][1] or 0, kv[0][0]))
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(md)
    print(f"\nsmallest budget within {a.tol:.2f} F1 of full: {best}")


def _show(a: argparse.Namespace) -> None:
    from .data import read_jsonl
    from .select import E5Scorer, bm25_scorer, select, whitespace_tokens

    ex = next(e for e in read_jsonl(a.data) if e.qid == a.qid) if a.qid else read_jsonl(a.data)[0]
    scorers = {"bm25": bm25_scorer}
    if a.strategy.startswith("e5"):
        scorers["e5"] = E5Scorer()
    sel = select(ex, a.strategy, a.budget, whitespace_tokens, scorers)
    print(
        f"Q: {ex.question}\nA: {ex.answer}\n--- {a.strategy} @ {a.budget} words ---\n{sel.context}"
    )


def main(argv: list[str] | None = None) -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # tables use Δ and en dashes (Windows consoles)
    p = argparse.ArgumentParser(prog="ctxbudget", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="sample HotpotQA distractor questions to JSONL")
    s.add_argument("--n", type=int, default=300)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="data/hotpot_sample.jsonl")
    s.set_defaults(func=_prepare)

    s = sub.add_parser("run", help="answer every (question, strategy, budget) cell (resumable)")
    s.add_argument("--data", default="data/hotpot_sample.jsonl")
    s.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    s.add_argument("--out", default="results/runs_qwen1.5b.jsonl")
    s.add_argument("--strategies", default="")
    s.add_argument("--budgets", default="")
    s.add_argument("--limit", type=int, default=0)
    s.set_defaults(func=_run)

    s = sub.add_parser("report", help="aggregate runs into a markdown + JSON summary")
    s.add_argument("--runs", default="results/runs_qwen1.5b.jsonl")
    s.add_argument("--out", default="results/summary_qwen1.5b.md")
    s.add_argument("--latency", default="results/latency_qwen1.5b.jsonl")
    s.add_argument("--tol", type=float, default=0.01)
    s.set_defaults(func=_report)

    s = sub.add_parser("latency", help="time single unbatched calls across prompt sizes")
    s.add_argument("--data", default="data/hotpot_sample.jsonl")
    s.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    s.add_argument("--out", default="results/latency_qwen1.5b.jsonl")
    s.add_argument("--limit", type=int, default=40)
    s.set_defaults(func=_latency)

    s = sub.add_parser("show", help="print the context one strategy builds for a question")
    s.add_argument("--data", default="data/hotpot_sample.jsonl")
    s.add_argument("--qid", default="")
    s.add_argument("--strategy", default="bm25-sent")
    s.add_argument("--budget", type=int, default=128)
    s.set_defaults(func=_show)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
