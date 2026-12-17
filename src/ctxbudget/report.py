"""Aggregate run rows into the results tables."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .metrics import paired_bootstrap


def load_rows(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _cell(r: dict) -> tuple[str, int | None]:
    return r["strategy"], r["budget"]


def summarize(rows: list[dict], reference: str = "full", n_boot: int = 2000) -> list[dict]:
    """One summary dict per (strategy, budget), with F1 difference to `reference` (paired)."""
    by_cell: dict[tuple, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_cell[_cell(r)][r["qid"]] = r
    ref = by_cell.get((reference, None), {})
    out = []
    for (strategy, budget), items in by_cell.items():
        qids = sorted(items)
        get = lambda k, q=qids, it=items: np.array([it[i][k] for i in q], dtype=float)  # noqa: E731
        s = {
            "strategy": strategy,
            "budget": budget,
            "n": len(qids),
            "context_tokens": float(get("context_tokens").mean()),
            "prompt_tokens": float(get("prompt_tokens").mean()),
            "em": float(get("em").mean()),
            "f1": float(get("f1").mean()),
            "support_recall": float(get("support_recall").mean()),
            "gold_para_recall": float(get("gold_para_recall").mean()),
        }
        common = [q for q in qids if q in ref]
        if ref and common and (strategy, budget) != (reference, None):
            a = np.array([items[q]["f1"] for q in common])
            b = np.array([ref[q]["f1"] for q in common])
            d, lo, hi = paired_bootstrap(a, b, n_boot=n_boot)
            s.update(df1=d, df1_lo=lo, df1_hi=hi)
        out.append(s)
    order = {"none": 0, "full": 1, "oracle-para": 2, "oracle-sent": 3}
    out.sort(key=lambda s: (s["budget"] or 0, order.get(s["strategy"], 9), s["strategy"]))
    return out


def by_type(rows: list[dict], cells: list[tuple[str, int | None]]) -> list[dict]:
    out = []
    for cell in cells:
        for qtype in sorted({r["qtype"] for r in rows}):
            sel = [r for r in rows if _cell(r) == cell and r["qtype"] == qtype]
            if sel:
                out.append(
                    {
                        "strategy": cell[0],
                        "budget": cell[1],
                        "qtype": qtype,
                        "n": len(sel),
                        "f1": float(np.mean([r["f1"] for r in sel])),
                        "support_recall": float(np.mean([r["support_recall"] for r in sel])),
                    }
                )
    return out


def smallest_budget_within(summary: list[dict], tol: float = 0.01) -> dict[str, int | None]:
    """Per budgeted strategy: smallest budget whose F1 is within `tol` of `full` (else None)."""
    full = next((s["f1"] for s in summary if s["strategy"] == "full"), None)
    best: dict[str, int | None] = {}
    for s in summary:
        if s["budget"] is None:
            continue
        best.setdefault(s["strategy"], None)
        ok = full is not None and s["f1"] >= full - tol
        if ok and (best[s["strategy"]] is None or s["budget"] < best[s["strategy"]]):
            best[s["strategy"]] = s["budget"]
    return best


def latency_p50(path: str | Path) -> dict[tuple[str, int | None], dict]:
    """Median single-call latency and prompt size per (strategy, budget) from a latency run."""
    path = Path(path)
    if not path.exists():
        return {}
    by_cell: dict[tuple, list[dict]] = defaultdict(list)
    for r in load_rows(path):
        by_cell[_cell(r)].append(r)
    return {
        cell: {
            "n": len(rs),
            "latency_p50_ms": float(np.median([r["latency_ms"] for r in rs])),
            "prompt_tokens_p50": float(np.median([r["prompt_tokens"] for r in rs])),
        }
        for cell, rs in by_cell.items()
    }


def markdown_table(summary: list[dict], latency: dict | None = None) -> str:
    latency = latency or {}
    head = (
        "| strategy | budget | ctx tokens | latency p50 (ms) | EM | F1 | ΔF1 vs full [95% CI] "
        "| support recall |\n|---|---:|---:|---:|---:|---:|---|---:|"
    )
    lines = [head]
    for s in summary:
        d = f"{s['df1']:+.3f} [{s['df1_lo']:+.3f}, {s['df1_hi']:+.3f}]" if "df1" in s else "–"
        lat = latency.get((s["strategy"], s["budget"]))
        lat_s = f"{lat['latency_p50_ms']:.0f}" if lat else "–"
        lines.append(
            f"| {s['strategy']} | {s['budget'] if s['budget'] is not None else '–'} "
            f"| {s['context_tokens']:.0f} | {lat_s} | {s['em']:.3f} "
            f"| {s['f1']:.3f} | {d} | {s['support_recall']:.2f} |"
        )
    return "\n".join(lines)
