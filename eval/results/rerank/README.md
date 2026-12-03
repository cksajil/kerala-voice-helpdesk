# Phase 1: cross-encoder re-ranker, dev result (Kaggle CPU, 4 vCPU Xeon 2.2 GHz, 2 torch threads)

Dev = held-out v1 in-scope (24) + answer_eval KB items (73), n = 97. Full table: `dev_table_kaggle.md`.

| retrieval | hit@1 | hit@3 | MRR@10 | graph hit@1 | added search time p50 / p90 | +RAM (load) |
|---|---|---|---|---|---|---|
| BM25 (v1 default) | **83** | 92 | 0.903 | **80** | 0.08 / 0.10 s | 0 |
| + bge-reranker-v2-m3 (568M) | 83 | **94** | **0.909** | 76 | +10–12 / +14–15 s | ~830 MB |
| + mmarco-mMiniLMv2-L12 (118M) | 77 | 90 | 0.864 | 75 | +1.0 / +1.2 s | ~850 MB* |
| + gte-multilingual-reranker-base (306M) | 65 | 89 | 0.801 | 69 | +4.4 / +5.4 s | ~2 GB* |

\* RSS deltas are noisy (one process ran k = 5 then k = 10; negative deltas in the raw table are freed memory).

**Decision: off by default (no gain).** The best model ties BM25 at hit@1, adds 2 at hit@3, but lowers the
answer-level graph hit@1 from 80 to 76 and adds ~10 s per question on CPU (v1 median answer is 10 s).
The small models are worse than BM25 at every metric: the hand-tuned service filter, facet and tier boosts
already carry the Malayalam signal that the multilingual MS-MARCO-trained cross-encoders lack.

**The blind set v2 was not used**: the rule is one run per *final candidate*, and no candidate was adopted.

Caveat: in this run the k = 5 and k = 10 rows are the same measurement (the eval asks for 10 candidates and
the retriever re-ranked all of them). The retriever now re-ranks only the first `HELPDESK_RERANK_K`; with the
best model tying at k = 10, a k = 5 rerun can only move fewer candidates and was not repeated.

Reproduce: push `notebooks/kaggle_rerank` (`kaggle kernels push -p notebooks/kaggle_rerank`) after updating
dataset `sajilck/kvh-code`, then `kaggle kernels output sajilck/kvh-rerank -p out`. Locally (slow):
`python -m eval.run_rerank --models none,BAAI/bge-reranker-v2-m3 --k 10 --sets dev`.
