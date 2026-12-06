# Cloud deploy (v1.1, Phase 4)

**Live text API:** the existing Hugging Face Space
[sajilck/malayalam-voice-assistant](https://huggingface.co/spaces/sajilck/malayalam-voice-assistant) now also
serves `ask` (Gradio API): the same help-desk graph and Gemma 4 E2B as the voice demo, without speech, not written
to the usage log, one request at a time.

```python
from gradio_client import Client
Client("sajilck/malayalam-voice-assistant").predict("ജനന സർട്ടിഫിക്കറ്റ് എങ്ങനെ കിട്ടും?", api_name="/ask")
# -> {"answer": ..., "route": ..., "refused": ..., "sources": [{"id", "title"}], "seconds": ...}
```
or `POST https://sajilck-malayalam-voice-assistant.hf.space/gradio_api/call/ask` with `{"data": ["<question>"]}`.

## Why not a separate Docker Space
Hugging Face refused to create one on 5 Dec 2026 (HTTP 402): Docker and Gradio Spaces on free cpu-basic now
need a PRO subscription. `deploy/hf_space/deploy.py` builds that Space from the repo's Dockerfile if PRO is
ever taken; Oracle Always Free and Google Cloud need a card (owner's decision: no).

## Numbers (5 Dec 2026)

| | value |
|---|---|
| restart after a push (build + app start) | 231 s (92 s build, 139 s to running; prompt-cache warm-up continues in the background) |
| latency, 46 dev questions, sequential, client side | p50 2.7 s, p90 5.5 s |
| same, server time inside the graph | p50 2.2 s, p90 5.0 s |
| RAM | not exposed by Hugging Face for a Space; Docker image measured locally at ~2.8 GB |
| cost per 1,000 answers | $0 (free Space). A separate Docker Space would cost the PRO subscription (~$9/month) |

The Space reports `zero-a10g` hardware: Gemma still runs on its CPU (llama-cpp, no GPU calls), but that CPU
is faster than Kaggle's 2-thread runs, so these numbers are lower than the eval latencies (router blind p50
6.4 s on Kaggle). Questions were the dev set (public in this repo), never the blind set or users' questions.

Reproduce: `python deploy/measure_space.py` (needs `gradio_client` and network access to the Space's
`*.hf.space` host); results in `eval/results/space_latency.json`.
