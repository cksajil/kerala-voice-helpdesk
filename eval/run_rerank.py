"""BM25 vs BM25 + cross-encoder re-ranking: retrieval quality, added latency, RAM. No LLM.

    python -m eval.run_rerank --models none,BAAI/bge-reranker-v2-m3 --k 5,10 --sets dev
    python -m eval.run_rerank --models none,<winner> --k 10 --sets blind      # once, final candidate only

Sets: dev = held-out v1 (in-scope items) + answer_eval (KB-grounded items); blind = held-out v2 (in-scope).
Per question: the retriever's top 10 (services and facet detected as in the graph) gives hit@1, hit@3 and
MRR@10 against the expected KB ids; the graph itself (HELPDESK_LLM=none) gives graph hit@1, the passage the
answer would be built from (routing, open match and follow-up pins included). Latency is the retriever
call per question; RAM is the process RSS after loading the model minus before. Meant for Kaggle CPU with
2 torch threads (notebooks/kaggle_rerank).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("HELPDESK_LLM", "none")
os.environ.setdefault("HELPDESK_CANON", "1")
os.environ.setdefault("HELPDESK_DENSE", "0")

HERE = Path(__file__).parent


def rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            return next(int(l.split()[1]) / 1024 for l in f if l.startswith("VmRSS:"))
    except OSError:
        return float("nan")


def items(which: str) -> list[dict]:
    out = []
    if which == "dev":
        for l in (HERE / "heldout_v1.jsonl").open(encoding="utf-8"):
            d = json.loads(l)
            if isinstance(d.get("expect_kb"), list):
                out.append({"set": "v1", "id": d["id"], "q": d["question"], "exp": d["expect_kb"]})
        for l in (HERE / "answer_eval.jsonl").open(encoding="utf-8"):
            d = json.loads(l)
            if d.get("kb_ids"):
                out.append({"set": "answer_eval", "id": d["id"], "q": d["question"], "exp": d["kb_ids"]})
    elif which == "blind":
        for l in (HERE / "heldout_v2.jsonl").open(encoding="utf-8"):
            d = json.loads(l)
            if isinstance(d.get("expect_kb"), list):
                out.append({"set": "v2", "id": d["id"], "q": d["question"], "exp": d["expect_kb"]})
    return out


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))] if xs else float("nan")


def run(model: str, k: int, rows: list[dict]) -> dict:
    from helpdesk import rerank
    from helpdesk.graph import build_graph
    from helpdesk.retriever import Retriever
    before = rss_mb()
    rerank._model, rerank._failed, rerank.MODEL, rerank.K = None, False, ("" if model == "none" else model), k
    ce = rerank.get()
    if model != "none" and ce is None:
        return {"model": model, "k": k, "error": "load failed"}
    ram = rss_mb() - before
    r = Retriever(dense=False)
    g = build_graph(r)
    r.search("ജനന സർട്ടിഫിക്കറ്റ്", k=10)                       # warm-up (first call loads lazily)
    per, lat = [], []
    for it in rows:
        t = time.perf_counter()
        ids = [h.doc["id"] for h in r.search(it["q"], k=10)]
        lat.append(time.perf_counter() - t)
        rank = next((i + 1 for i, x in enumerate(ids) if x in it["exp"]), None)
        s = g.invoke({"query": it["q"]})
        src = (s.get("sources") or [{}])[0].get("id")
        per.append({**it, "top": ids[:3], "rank": rank, "graph_top": src, "graph_hit": src in it["exp"],
                    "route": s.get("route")})
    res = {"model": model, "k": k, "n": len(per), "ram_mb": round(ram), "load_s": round(getattr(ce, "load_s", 0), 1)}
    for name in sorted({p["set"] for p in per}) + ["all"]:
        sub = [p for p in per if name == "all" or p["set"] == name]
        res[name] = {"n": len(sub),
                     "hit1": sum(p["rank"] == 1 for p in sub), "hit3": sum(bool(p["rank"]) and p["rank"] <= 3 for p in sub),
                     "mrr": round(sum(1 / p["rank"] for p in sub if p["rank"]) / len(sub), 3),
                     "graph_hit1": sum(p["graph_hit"] for p in sub)}
    res["search_s_p50"], res["search_s_p90"] = round(pct(lat, .5), 3), round(pct(lat, .9), 3)
    res["per_question"] = per
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="none")
    ap.add_argument("--k", default="10")
    ap.add_argument("--sets", default="dev", choices=["dev", "blind"])
    ap.add_argument("--out", default=str(HERE / "results" / "rerank"))
    a = ap.parse_args()
    rows = items(a.sets)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for m in a.models.split(","):
        for k in ([10] if m == "none" else [int(x) for x in a.k.split(",")]):
            res = run(m, k, rows)
            results.append(res)
            print(json.dumps({x: y for x, y in res.items() if x != "per_question"}, ensure_ascii=False), flush=True)
            (out / f"{a.sets}_{m.replace('/', '__')}_k{k}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    lines = ["| model | k | set | n | hit@1 | hit@3 | MRR@10 | graph hit@1 | search p50 / p90 s | +RAM MB |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['model']} | {r['k']} | load failed |")
            continue
        for name in [x for x in r if isinstance(r[x], dict)]:
            s = r[name]
            lines.append(f"| {r['model']} | {r['k']} | {name} | {s['n']} | {s['hit1']} | {s['hit3']} | {s['mrr']} | "
                         f"{s['graph_hit1']} | {r['search_s_p50']} / {r['search_s_p90']} | {r['ram_mb']} |")
    (out / f"{a.sets}_table.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
