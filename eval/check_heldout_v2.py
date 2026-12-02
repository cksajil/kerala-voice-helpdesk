"""Checks for the blind held-out set v2 (eval/heldout_v2.jsonl), written 2 Dec 2026 for v1.1.

    python -m eval.check_heldout_v2

v1 (eval/heldout_v1.jsonl) was seen while fixing v1, so it is now a dev set. v2 is the blind set for
v1.1: written before any v1.1 change was measured, never run before the freeze, and used once per final
candidate. Same checks as v1, and v1 itself is added to the pool of older questions.
"""
from __future__ import annotations

import json
from pathlib import Path

from eval import check_heldout as H

HELDOUT = H.ROOT / "eval" / "heldout_v2.jsonl"
SHA256 = "e0c36017f64207d10ee26860600dcd1c27270d8dd4bf92c1b45a00b3d466a69c"


def load() -> list[dict]:
    return H.load(HELDOUT)


def label_errors(rows: list[dict]) -> list[str]:
    from helpdesk import fees
    kb_ids = {json.loads(l)["id"] for l in (H.ROOT / "data" / "kb.jsonl").open(encoding="utf-8")}
    errs = []
    if len({r["id"] for r in rows}) != len(rows):
        errs.append("duplicate ids")
    for r in rows:
        kb = r["expect_kb"]
        if isinstance(kb, list):
            errs += [f"{r['id']}: unknown kb id {k}" for k in kb if k not in kb_ids]
        if r["category"] == "out_of_scope" and kb != "refuse":
            errs.append(f"{r['id']}: out_of_scope must expect refuse")
        if r["category"] in ("weather", "news") and r["route"] != r["category"]:
            errs.append(f"{r['id']}: route should be {r['category']}")
    # band fees from the code, the questions' quantities written out by hand
    band = {"v02": fees.registration_fee(10)[0], "v03": fees.registration_fee(120)[0],
            "v07": fees.marriage_fee(30)[0], "v08": fees.marriage_fee(7 * 365)[0],
            "v11": fees.licence_fee(15e5, "svc"), "v12": fees.licence_fee(70e5, "mfg")}
    by_id = {r["id"]: r for r in rows}
    for i, fee in band.items():
        if by_id[i]["expect_fee"] != str(fee):
            errs.append(f"{i}: expect_fee {by_id[i]['expect_fee']} but fees.py gives {fee}")
    return errs


def nearest(rows: list[dict]) -> list[tuple[str, float, str, str]]:
    pool = H.existing_questions() + [("heldout_v1", r["question"]) for r in H.load()]
    out = []
    for r in rows:
        best = max(pool, key=lambda x: H.sim(r["question"], x[1]))
        out.append((r["id"], H.sim(r["question"], best[1]), best[0], best[1]))
    return out


if __name__ == "__main__":
    rows = load()
    for e in label_errors(rows) or ["labels ok"]:
        print(e)
    for i, s, src, q in sorted(nearest(rows), key=lambda x: -x[1])[:10]:
        print(f"{i:4} {s:.2f} {src:22} {q}")
