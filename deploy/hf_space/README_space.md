---
title: Kerala Voice Helpdesk API
emoji: 🏛️
colorFrom: green
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
license: mit
short_description: Malayalam local-government help desk API (CPU, Gemma 4 E2B)
---

FastAPI service of [kerala-voice-helpdesk](https://github.com/cksajil/kerala-voice-helpdesk), same image as
`docker compose up`. CPU only (free cpu-basic), Gemma 4 E2B Q4_0 in-process, BM25 over the checked KB.
No LangSmith, no request logging. `GET /health`, `POST /ask {"query": "..."}`, docs at `/docs`.
