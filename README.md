# rag-context-budget

**How many context tokens does a RAG reader actually need?** This project gives a local LLM
reader a *token budget* instead of every retrieved passage, and measures what that does to
answer quality, prompt size and latency. Context is selected by BM25 or a dense encoder
(multilingual-e5-small), at paragraph or sentence granularity, under budgets of 64 to 512
tokens, and compared with no context, the full context and an oracle that keeps only the gold
supporting sentences.

Data: 100 questions drawn with a fixed seed from the **HotpotQA distractor** validation set
(2 gold paragraphs + 8 distractors per question, multi-hop). Reader: **Qwen2.5-1.5B-Instruct**,
fp16, greedy decoding, on one RTX 4060 laptop GPU. All numbers below were measured by the code in
this repository; the raw per-answer rows are in `results/`.

## Results

`ctx tokens` = mean context size in reader tokens. `ΔF1` is the paired difference to `full`,
with a 95% bootstrap interval over questions (2,000 resamples). Latency = median of single,
unbatched calls on 40 questions (measured only for the cells marked).

| strategy | budget | ctx tokens | latency p50 (ms) | EM | F1 | ΔF1 vs full [95% CI] | support recall |
|---|---:|---:|---:|---:|---:|---|---:|
| none | – | 0 | 612 | 0.100 | 0.204 | -0.313 [-0.403, -0.226] | 0.00 |
| full | – | 1349 | 826 | 0.390 | 0.517 | – | 1.00 |
| oracle-para | – | 235 | – | 0.500 | 0.658 | +0.141 [+0.067, +0.219] | 1.00 |
| oracle-sent | – | 98 | 652 | 0.500 | 0.651 | +0.134 [+0.051, +0.219] | 1.00 |
| bm25-sent | 128 | 123 | – | 0.360 | 0.479 | -0.038 [-0.127, +0.052] | 0.58 |
| e5-sent | 128 | 123 | 662 | 0.260 | 0.368 | -0.149 [-0.246, -0.050] | 0.60 |
| bm25-para | 256 | 226 | – | 0.320 | 0.442 | -0.074 [-0.151, +0.001] | 0.63 |
| bm25-sent | 256 | 251 | – | 0.390 | 0.503 | -0.014 [-0.093, +0.071] | 0.76 |
| e5-para | 256 | 226 | – | 0.350 | 0.458 | -0.059 [-0.146, +0.025] | 0.73 |
| e5-sent | 256 | 252 | 601 | 0.350 | 0.459 | -0.058 [-0.140, +0.022] | 0.77 |
| random-para | 256 | 232 | – | 0.240 | 0.326 | -0.191 [-0.275, -0.105] | 0.27 |
| bm25-para | 512 | 479 | – | 0.370 | 0.516 | -0.001 [-0.089, +0.085] | 0.82 |
| e5-para | 512 | 475 | – | 0.430 | 0.546 | +0.029 [-0.049, +0.109] | 0.90 |
| e5-sent | 512 | 505 | 647 | 0.400 | 0.510 | -0.007 [-0.091, +0.077] | 0.90 |
| random-para | 512 | 478 | – | 0.330 | 0.410 | -0.107 [-0.188, -0.023] | 0.43 |

The full table (24 cells, budgets 64/128/256/512 for every strategy) is in
[`results/summary_qwen1.5b.md`](results/summary_qwen1.5b.md) and, with per-type scores and
latency, in `results/summary_qwen1.5b.json`.

What the numbers say:

- **Distractors hurt the small reader.** Keeping only the gold supporting sentences (98 tokens)
  beats the full 1,349-token context by +0.13 F1 (CI clear of zero). The full context is not an
  upper bound: it is a noisy one.
- **About a third of the context is enough.** e5 paragraphs at a 512-token budget (35% of the
  full context) and BM25 sentences at 256 tokens (19%) are statistically indistinguishable from
  the full context; at 128 tokens BM25 sentences are still within the interval.
- **Retrieval recall is the bottleneck, not the budget.** Support recall at 256 tokens is
  0.73-0.77 and F1 follows it; the oracle gap (+0.13 F1) is what better retrieval or reranking
  could still win.
- **Sentence vs paragraph depends on the budget.** At small budgets, sentences pack more
  evidence (BM25-sent at 128: 0.479 F1 vs BM25-para 0.329); at 512, whole e5 paragraphs win
  because a bridge question needs the surrounding sentences.
- **Selection must be better than random.** Random paragraphs at the same budgets lose 0.11 to
  0.29 F1, so the gains above come from the ranking, not from shorter prompts alone.
- **Latency.** With a 1.5B model on GPU, a full prompt costs a median 826 ms vs 601-662 ms for
  budgets up to 512 tokens (about 20-27% less). On this hardware, prompt length matters less
  than one might expect; it would matter more on CPU or with larger models and batch traffic.
- **By question type** (full vs e5-sent@256): bridge questions keep most of their F1
  (0.461 → 0.436), comparison questions lose more (0.714 → 0.541) because both entities must
  survive the cut.

## Architecture

```mermaid
flowchart LR
    A[HotpotQA distractor<br/>question + 10 paragraphs] --> B{strategy}
    B -->|none / full / oracle| R
    B -->|bm25 / e5 / random| C[score units<br/>paragraphs or sentences]
    C --> D[greedy fill<br/>under token budget]
    D --> E[render in original order<br/>with paragraph titles]
    E --> R[Qwen2.5-1.5B reader<br/>greedy, short answer]
    R --> M[EM / F1 / support recall<br/>prompt tokens]
    R --> L[single-call latency]
    M --> S[paired bootstrap vs full<br/>summary tables]
    L --> S
```

- `select.py`: strategies. Every strategy returns the set of (paragraph, sentence) units it keeps,
  rendered in the original order with titles, so strategies differ only in *what* they keep.
  Budgets are counted with the reader's own tokenizer. A unit that would overflow is skipped
  and a later, shorter one may still fit.
- `reader.py`: Qwen reader, batched (left padding) for the accuracy grid, unbatched for latency.
- `experiment.py`: resumable grid runner (one JSON line per answer) and the latency runner.
- `metrics.py`: SQuAD-style EM/F1 and a paired bootstrap.
- `report.py`: per-cell summary, smallest budget within a tolerance of `full`, per-type scores,
  latency medians.

## How to run

```bash
pip install -e ".[dev]"          # tests and lint only (no GPU needed)
pytest -q && ruff check . && ruff format --check .

pip install -e ".[llm]"          # torch, transformers, sentence-transformers, datasets
ctxbudget prepare --n 300 --seed 0          # sample HotpotQA distractor questions to data/
ctxbudget run --limit 100                   # accuracy grid (resumable) -> results/runs_*.jsonl
ctxbudget latency --limit 40                # single-call latency -> results/latency_*.jsonl
ctxbudget report                            # tables -> results/summary_qwen1.5b.{md,json}
ctxbudget show --strategy bm25-sent --budget 128   # print the context one strategy builds
```

The full grid is 100 questions x 24 cells = 2,400 answers (all cells of a question go in one
batched call); the latency run is 40 questions x 7 cells = 280 timed calls.

## Limitations

- 100 questions, one reader (1.5B), one dataset: the confidence intervals are wide (about ±0.08
  F1), so "indistinguishable from full" means "not shown to be worse at this sample size".
- HotpotQA distractor gives every question its own 10 paragraphs, so retrieval here is
  reranking within a small pool, not search over a corpus.
- EM/F1 on short answers penalise correct paraphrases; no LLM judge was used.
- Latency was measured on one consumer GPU with batch size 1; it says little about throughput
  under load or CPU serving.
- No reranker or query rewriting was tried; the oracle gap suggests that is where to look next.

## En bref (FR)

Ce projet mesure combien de tokens de contexte un lecteur RAG (Qwen2.5-1.5B en local) doit
réellement recevoir. Sur 100 questions multi-sauts de HotpotQA (distracteurs), garder seulement
les phrases utiles (98 tokens) bat le contexte complet (1 349 tokens) de +0,13 F1 : les
distracteurs dégradent le petit modèle. Avec une sélection BM25 ou e5 sous budget, environ un
tiers du contexte suffit pour rester au niveau du contexte complet (e5 par paragraphes à 512
tokens, BM25 par phrases à 256), avec une latence médiane réduite d'environ 20 à 27 %. Le
facteur limitant est le rappel de la sélection, pas le budget. Tests pytest, ruff et CI GitHub
Actions inclus ; tous les chiffres sont mesurés et les sorties brutes sont dans `results/`.

## License

Code: MIT (see `LICENSE`). HotpotQA is distributed under CC BY-SA 4.0 (Yang et al., 2018); the
answer rows in `results/` contain short gold answers and model predictions derived from it.
