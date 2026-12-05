"""Latency of the live Space's text API (v1.1, Phase 4).

    python deploy/measure_space.py [space id] [n]

Sends the dev set's questions (held-out v1, already public in this repo; never the blind set or users'
questions) one at a time to /ask and reports client-side p50/p90 and the server's own time per answer.
"""
import json, statistics, sys, time
from pathlib import Path

from gradio_client import Client

space = sys.argv[1] if len(sys.argv) > 1 else "sajilck/malayalam-voice-assistant"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 46
qs = [json.loads(l)["question"] for l in (Path(__file__).parents[1] / "eval/heldout_v1.jsonl").open(encoding="utf-8")][:n]
t = time.perf_counter()
c = Client(space, verbose=False)
print(f"client connect {time.perf_counter() - t:.1f}s")
rows = []
for q in qs:
    t = time.perf_counter()
    r = c.predict(q, api_name="/ask")
    rows.append({"client_s": round(time.perf_counter() - t, 2), **r})
    print(rows[-1]["client_s"], r.get("seconds"), r.get("route"), flush=True)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(p * (len(xs) - 1)))]


cl, sv = [r["client_s"] for r in rows], [r["seconds"] for r in rows if "seconds" in r]
out = {"space": space, "n": len(rows), "client_p50": pct(cl, .5), "client_p90": pct(cl, .9),
       "server_p50": pct(sv, .5), "server_p90": pct(sv, .9), "server_mean": round(statistics.mean(sv), 2)}
print(json.dumps(out))
Path("eval/results").mkdir(exist_ok=True)
Path("eval/results/space_latency.json").write_text(json.dumps({**out, "rows": rows}, ensure_ascii=False, indent=1))
