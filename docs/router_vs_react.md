# Router vs ReAct (v1.1, Phase 3)

Same Gemma 4 E2B Q4_0 (llama-cpp-python, in-process, 2 threads), same BM25 KB, same tools.
- **Router** (default): keyword/service router → one tool → at most one LLM call to phrase the answer.
- **ReAct** (`REPLY_ENGINE=react`): Gemma picks `kb_search`, `fee`, `weather`, `news`, `answer` or `decline`
  each step as JSON constrained by a llama.cpp grammar; at most 3 tool calls, then it must answer or decline.

Both engines were run back to back in one Kaggle kernel per set, so latency compares within a set only
(the dev run got an Intel Xeon 2.2 GHz, the blind run an AMD EPYC 7B12).

## Blind held-out v2 (51 questions, run once)

| | router | ReAct |
|---|---|---|
| in-scope answers correct | **19/30** | 14/30 |
| fee correct | 6/12 | 6/12 |
| answer from the right KB entry (hit@1) | **22/30** | 13/30 |
| route correct | **50/51** | 44/51 |
| weather / news | 5/5, 5/5 | 5/5, 5/5 |
| off-topic declined (refusal recall) | **6/7** | 3/7 |
| refusal precision | **6/9** | 3/6 |
| in-scope questions wrongly refused | 3 | 3 |
| tool-call errors (bad JSON, bad args, repeats, limit) | — | 0 |
| LLM calls per question | **0.67** | 1.90 |
| latency p50 / p90 | **6.4 / 10.5 s** | 18.5 / 26.4 s |

## Dev (held-out v1, 46 questions)

| | router | ReAct |
|---|---|---|
| in-scope answers correct | **16/24** | 11/24 |
| fee correct | **5/8** | 2/8 |
| hit@1 | **20/24** | 16/24 |
| route correct | **46/46** | 42/46 |
| weather | 0/5 * | 5/5 |
| off-topic declined | 7/7 | 7/7 |
| LLM calls per question | **0.57** | 1.85 |
| latency p50 / p90 | **10.5 / 20.5 s** | 27.4 / 42.1 s |

\* Open-Meteo timed out (6 s) on all five calls during the router's dev run; it was back for ReAct. Not an
engine difference (the router got 5/5 on blind weather).

## What goes wrong with ReAct

- The grammar works: no malformed steps, bad arguments, repeated calls or limit hits in 97 questions.
- **Its search query is worse than the user's question.** Gemma rewrites the question into a short query
  ("ജനന രജിസ്ട്രേഷൻ നടപടിക്രമം") that loses the distinctive words the router's BM25 + facet boosts use,
  so hit@1 drops from 22 to 13 on blind.
- **It ignores tool output.** On fee questions it calls `fee` correctly, then writes "contact the office" or
  its own amount instead of the computed one.
- **Off-topic questions get answered.** The router declines anything with no service keyword; ReAct asks
  Gemma, which tries to help (4 of 7 off-topic blind questions answered).
- Two to three LLM calls per question on a 2-thread CPU: ~3× the latency.

## Decision

Router stays the default. ReAct is kept as an opt-in engine (`REPLY_ENGINE=react`) for experiments with a
stronger model. With a 2B model on CPU, the fixed pipeline is both more accurate and ~3× faster.

Reproduce: update dataset `sajilck/kvh-code`, set `which` in `notebooks/kaggle_react/react.py`, then
`kaggle kernels push -p notebooks/kaggle_react` and `kaggle kernels output sajilck/kvh-react -p out`.
Single engine locally: `python -m eval.run_heldout --engine react --set eval/heldout_v1.jsonl --tag dev_react`.
Raw rows: `eval/results/react/`.
