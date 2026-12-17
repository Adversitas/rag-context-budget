import json

import numpy as np
import pytest

from ctxbudget.data import Example, Paragraph, from_hf_row, read_jsonl, write_jsonl
from ctxbudget.experiment import CachedScorer, grid, run_grid
from ctxbudget.metrics import (
    clean_prediction,
    exact_match,
    f1_score,
    normalize_answer,
    paired_bootstrap,
)
from ctxbudget.reader import ReaderOutput, build_messages
from ctxbudget.report import latency_p50, markdown_table, smallest_budget_within, summarize
from ctxbudget.select import (
    bm25_scorer,
    cut_fill,
    gold_para_recall,
    greedy_fill,
    para_units,
    render,
    select,
    support_recall,
    whitespace_tokens,
)


def make_example() -> Example:
    return Example(
        qid="q1",
        question="Which river flows through Valence?",
        answer="the Rhône",
        qtype="bridge",
        paragraphs=[
            Paragraph("Lyon", ["Lyon is a city.", "It has two rivers."]),
            Paragraph("Valence", ["Valence is a town in Drôme.", "The Rhône flows through it."]),
            Paragraph("Paris", ["Paris is the capital.", "The Seine flows through Paris."]),
        ],
        support=[("Valence", 0), ("Valence", 1)],
    )


def test_normalize_and_scores():
    assert normalize_answer("The Rhône!") == "rhône"
    assert exact_match("Rhône", "the Rhône") == 1.0
    assert f1_score("river Rhône", "the Rhône") == pytest.approx(2 / 3)
    assert f1_score("yes", "no") == 0.0
    assert f1_score("no", "no") == 1.0


def test_clean_prediction():
    assert clean_prediction("Answer: Paris.\nBecause...") == "Paris"
    assert clean_prediction("  yes ") == "yes"


def test_render_keeps_original_order_and_titles():
    ex = make_example()
    keep = {("Paris", 1), ("Valence", 1), ("Valence", 0)}
    assert render(ex, keep) == (
        "Valence: Valence is a town in Drôme. The Rhône flows through it.\n"
        "Paris: The Seine flows through Paris."
    )
    assert render(ex, set()) == ""
    assert render(ex).count("\n") == 2


def test_greedy_fill_respects_budget_and_skips_overflow():
    ex = make_example()
    groups = para_units(ex)
    keep = greedy_fill(ex, [groups[1], groups[0], groups[2]], 12, whitespace_tokens)
    assert whitespace_tokens(render(ex, keep)) <= 12
    assert {t for t, _ in keep} == {"Valence"}
    # budget too small for any paragraph: nothing kept
    assert greedy_fill(ex, groups, 3, whitespace_tokens) == set()


def test_cut_fill_stops_at_first_overflow():
    ex = make_example()
    groups = para_units(ex)
    keep = cut_fill(ex, [groups[1], groups[0]], 15, whitespace_tokens)
    assert ("Valence", 0) in keep and ("Valence", 1) in keep
    assert whitespace_tokens(render(ex, keep)) <= 15


def test_bm25_ranks_relevant_sentence_first():
    texts = [
        "Lyon: Lyon is a city.",
        "Valence: The Rhône flows through Valence.",
        "Paris: Paris is the capital.",
    ]
    scores = bm25_scorer("river through Valence", texts)
    assert scores[1] == max(scores) > scores[0]


@pytest.mark.parametrize("budget", [8, 12, 20, 40])
def test_budgeted_strategies_never_exceed_budget(budget):
    ex = make_example()
    scorers = {"bm25": bm25_scorer}
    for strategy in ["random-para", "bm25-para", "bm25-sent", "bm25-para_cut"]:
        sel = select(ex, strategy, budget, whitespace_tokens, scorers)
        assert whitespace_tokens(sel.context) <= budget, strategy


def test_sentence_selection_finds_support_under_tight_budget():
    ex = make_example()
    sel = select(ex, "bm25-sent", 8, whitespace_tokens, {"bm25": bm25_scorer})
    assert ("Valence", 1) in sel.keep
    assert support_recall(ex, sel.keep) == 0.5
    assert gold_para_recall(ex, sel.keep) == 1.0


def test_unbudgeted_strategies():
    ex = make_example()
    assert select(ex, "none", None, whitespace_tokens).context == ""
    assert support_recall(ex, select(ex, "oracle-sent", None, whitespace_tokens).keep) == 1.0
    full = select(ex, "full", None, whitespace_tokens)
    assert len(full.keep) == 6
    with pytest.raises(ValueError):
        select(ex, "bm25-sent", None, whitespace_tokens, {"bm25": bm25_scorer})
    with pytest.raises(ValueError):
        select(ex, "e5-sent", 10, whitespace_tokens, {"bm25": bm25_scorer})


def test_random_selection_is_seeded():
    ex = make_example()
    a = select(ex, "random-para", 12, whitespace_tokens, seed=1).keep
    b = select(ex, "random-para", 12, whitespace_tokens, seed=1).keep
    assert a == b


def test_jsonl_roundtrip(tmp_path):
    ex = make_example()
    path = tmp_path / "x.jsonl"
    write_jsonl([ex], path)
    back = read_jsonl(path)[0]
    assert back == ex


def test_from_hf_row():
    row = {
        "id": "a",
        "question": "q?",
        "answer": "x",
        "type": "comparison",
        "context": {"title": ["T1", "T2"], "sentences": [["s1 ", "s2"], ["s3"]]},
        "supporting_facts": {"title": ["T1", "T2"], "sent_id": [1, 0]},
    }
    ex = from_hf_row(row)
    assert ex.paragraphs[0].sentences == ["s1", "s2"]
    assert ex.support == [("T1", 1), ("T2", 0)]
    assert ex.gold_titles == {"T1", "T2"}


def test_paired_bootstrap():
    a = np.array([1.0, 1.0, 0.0, 1.0])
    d, lo, hi = paired_bootstrap(a, a)
    assert d == lo == hi == 0.0
    d, lo, hi = paired_bootstrap(np.ones(50), np.zeros(50))
    assert d == 1.0 and lo == 1.0
    with pytest.raises(ValueError):
        paired_bootstrap(np.ones(2), np.ones(3))


def test_cached_scorer_calls_once():
    calls = []

    def scorer(q, texts):
        calls.append(q)
        return [0.0] * len(texts)

    cs = CachedScorer(scorer)
    cs("q", ["a", "b"])
    cs("q", ["a", "b"])
    assert len(calls) == 1


def test_build_messages():
    msgs = build_messages("ctx", "q?")
    assert msgs[0]["role"] == "system" and "ctx" in msgs[1]["content"]
    assert "Context" not in build_messages("", "q?")[1]["content"]


class FakeReader:
    """Answers with the paragraph title that contains 'flows', if present in the context."""

    def count(self, text):
        return whitespace_tokens(text)

    def answer_many(self, items):
        outs = []
        for ctx, _ in items:
            pred = "the Rhône" if "Rhône flows" in ctx else "unknown"
            outs.append(ReaderOutput(pred, len(ctx.split()), 0.0))
        return outs


def test_run_grid_and_report(tmp_path):
    ex = make_example()
    out = tmp_path / "runs.jsonl"
    cells = grid(["bm25-sent", "random-para"], [8, 40])
    n = run_grid([ex], FakeReader(), {"bm25": bm25_scorer}, out, cells=cells)
    assert n == len(cells)
    # resumable: a second call writes nothing
    assert run_grid([ex], FakeReader(), {"bm25": bm25_scorer}, out, cells=cells) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    by = {(r["strategy"], r["budget"]): r for r in rows}
    assert by[("full", None)]["f1"] == 1.0
    assert by[("none", None)]["f1"] == 0.0
    assert by[("bm25-sent", 8)]["f1"] == 1.0
    summary = summarize(rows, n_boot=100)
    assert any(s["strategy"] == "bm25-sent" and "df1" in s for s in summary)
    assert smallest_budget_within(summary)["bm25-sent"] == 8
    assert "| full |" in markdown_table(summary)


def test_latency_p50_and_table_column(tmp_path):
    path = tmp_path / "lat.jsonl"
    rows = [
        {"strategy": "full", "budget": None, "prompt_tokens": p, "latency_ms": ms}
        for p, ms in [(1000, 900.0), (1200, 1100.0), (1100, 1000.0)]
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    lat = latency_p50(path)
    assert lat[("full", None)]["latency_p50_ms"] == 1000.0
    assert lat[("full", None)]["prompt_tokens_p50"] == 1100.0
    summary = [
        {
            "strategy": "full",
            "budget": None,
            "n": 3,
            "context_tokens": 900.0,
            "em": 0.5,
            "f1": 0.6,
            "support_recall": 1.0,
        }
    ]
    line = markdown_table(summary, lat).splitlines()[-1]
    assert line.count("|") == markdown_table(summary).splitlines()[0].count("|")
    assert "| 1000 |" in line
    assert latency_p50(tmp_path / "missing.jsonl") == {}
