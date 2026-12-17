"""HotpotQA (distractor setting) loading and the example format used everywhere else."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Paragraph:
    title: str
    sentences: list[str]


@dataclass
class Example:
    qid: str
    question: str
    answer: str
    qtype: str
    paragraphs: list[Paragraph]
    # supporting facts as (title, sentence index) pairs
    support: list[tuple[str, int]] = field(default_factory=list)

    @property
    def gold_titles(self) -> set[str]:
        return {t for t, _ in self.support}

    def to_dict(self) -> dict:
        return {
            "qid": self.qid,
            "question": self.question,
            "answer": self.answer,
            "qtype": self.qtype,
            "paragraphs": [{"title": p.title, "sentences": p.sentences} for p in self.paragraphs],
            "support": [list(s) for s in self.support],
        }

    @classmethod
    def from_dict(cls, d: dict) -> Example:
        return cls(
            qid=d["qid"],
            question=d["question"],
            answer=d["answer"],
            qtype=d["qtype"],
            paragraphs=[Paragraph(p["title"], list(p["sentences"])) for p in d["paragraphs"]],
            support=[(t, int(i)) for t, i in d["support"]],
        )


def from_hf_row(row: dict) -> Example:
    """Convert one row of the Hugging Face `hotpotqa/hotpot_qa` (distractor) dataset."""
    ctx = row["context"]
    paragraphs = [
        Paragraph(title, [s.strip() for s in sents])
        for title, sents in zip(ctx["title"], ctx["sentences"], strict=True)
    ]
    sf = row["supporting_facts"]
    support = list(zip(sf["title"], (int(i) for i in sf["sent_id"]), strict=True))
    return Example(
        qid=row["id"],
        question=row["question"],
        answer=row["answer"],
        qtype=row["type"],
        paragraphs=paragraphs,
        support=support,
    )


def sample_hotpot(n: int, seed: int = 0, split: str = "validation") -> list[Example]:
    """Draw a seeded random sample of `n` questions from the HotpotQA distractor split."""
    from datasets import load_dataset  # optional dependency

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    return [from_hf_row(ds[i]) for i in sorted(idx[:n])]


def write_jsonl(examples: list[Example], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[Example]:
    with Path(path).open(encoding="utf-8") as f:
        return [Example.from_dict(json.loads(line)) for line in f if line.strip()]
