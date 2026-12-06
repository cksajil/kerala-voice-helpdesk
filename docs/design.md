# Design (v1.1)

```mermaid
flowchart LR
    U[Voice] --> ASR[IndicConformer-600M RNNT<br/>+ chillu restore] --> Q[Malayalam text]
    T[Text API / CLI / MCP] --> Q
    Q --> R{Keyword router<br/>REPLY_ENGINE=router}
    R -->|service| B[BM25 + service filter<br/>+ facet / tier boosts] --> C[Fee calculator<br/>fees.py]
    C --> G[Gemma 4 E2B Q4_0<br/>llama.cpp, 1 call]
    B --> G
    R -->|weather| W[Open-Meteo<br/>68 towns] --> A
    R -->|news| N[RSS] --> A
    R -->|other| S[Scope reply / refusal] --> A
    G -->|UNSURE| S
    G --> A[Answer] --> TTS[MMS-TTS VITS] --> V[Spoken reply]
    Q -.->|REPLY_ENGINE=react| RA[Gemma agent<br/>JSON tools, ≤3 calls] -.-> A
```

## Budget per question (router, Kaggle CPU 2 threads, blind v2)

| stage | p50 | p90 | memory |
|---|---|---|---|
| router (keywords) | 0.01 s | 0.19 s | — |
| retrieve (BM25 over 2,791 passages) | 0.23 s | 0.38 s | small (in API container) |
| fee calculator | <0.01 s | <0.01 s | — |
| weather / news HTTP | 0.7 s / 1.1 s | (6 s timeout) | — |
| Gemma answer (one call, prompt cache) | 6.8 s | 10.4 s | ~3 GB GGUF + KV, cache 512–2048 MB |
| **total** | **6.4 s** | **10.5 s** | API container ~2.8 GB |

On the Space (faster CPU): p50 2.7 s, p90 5.5 s for the text API. Voice adds ASR and TTS (a few seconds each on CPU).
0.67 LLM calls per question: refusals, weather tool failures and scope replies skip the LLM.

## Cost
Free Space: $0 per 1,000 answers. Self-hosted 2-vCPU VM at ~6 s per answer serves ~600 answers/hour on one
worker; assuming ~$0.05/hour for that size (not priced for a specific provider), about $0.08 per 1,000 answers plus idle time. No paid APIs.

## Failure modes
- **Wrong passage first** (8/30 blind): close services share words; facet boosts help, a re-ranker did not.
- **Fees** (6/12 blind): questions that give the amount or time in words the parser misses; the answer then
  falls back to the passage's table.
- **KB gaps answered** (3/4 blind): Gemma answers from a near passage instead of saying UNSURE.
- **External tools**: Open-Meteo timed out for a whole run once (dev); answers then apologise, no fabrication.
- **One request at a time**: a second visitor waits; the text API shares the queue with the voice demo.

## At 10× traffic
The LLM is the whole cost: one worker answers ~10 questions/minute at p50. 10× needs several replicas (each
needs ~3 GB RAM, no shared state except the prompt cache, which is per process) behind a queue, a cache of
frequent answers keyed by (KB entry, fee inputs), and the scope/refusal paths kept LLM-free. Retrieval and
routing would not change. The Space's single-queue design would not scale: a container host (or HF PRO
Docker Space with `deploy/hf_space/deploy.py`) with 2–4 replicas would.

## Router vs ReAct
The router makes one LLM call at most and lets code choose the tool; ReAct lets a 2B model choose. On blind
v2 the router was better on every accuracy measure and ~3× faster ([router_vs_react.md](router_vs_react.md)).
ReAct stays opt-in for a stronger model.
