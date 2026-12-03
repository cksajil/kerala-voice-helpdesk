"""MCP server: the help desk's knowledge-base search and fee calculator as tools (v1.1, Phase 2).

    pip install -r requirements-mcp.txt          # its own virtualenv (see the README)
    python -m helpdesk.mcp_server                # stdio transport, for Claude Desktop and other MCP clients

Tools (typed schemas; invalid input comes back as a tool error, not a crash):
  search_kb(query, k=3, service=None)   the retriever the help desk uses (BM25, service filter, facet boost,
                                         tier boost; the re-ranker too when HELPDESK_RERANK is set)
  get_entry(entry_id)                    one knowledge-base entry by id, with its source and check date
  calculate_fee(kind, ...)               the fee bands in helpdesk/fees.py (registration delay, marriage delay,
                                         trade licence by investment and sector), the same code the help desk uses
No LLM, no network calls, no logging of the queries: everything runs in this process on local data.
"""
from __future__ import annotations

from typing import Annotated, Literal

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field

from . import fees
from .intent import SERVICES

mcp = FastMCP("kerala-voice-helpdesk",
              instructions="Kerala local-body (panchayat / municipality) services: search the help desk's "
                           "knowledge base of official-source entries (mostly Malayalam) and compute fees "
                           "with the official bands. Answer only from what the tools return.")

Service = Literal[tuple(SERVICES)]          # birth_death, marriage, building_permit, trade_licence, pension, ...
_retriever = None


def retriever():
    global _retriever
    if _retriever is None:
        from .retriever import Retriever
        _retriever = Retriever(dense=False)
    return _retriever


class Passage(BaseModel):
    id: str
    title: str
    text: str = Field(description="The entry's text (Malayalam), as the help desk would answer from it")
    service: str | None = None
    tier: int | None = Field(None, description="1 = hand-checked entry, 2 = citizen-charter passage")
    source: str | None = Field(None, description="Official source URL(s)")
    checked: str | None = Field(None, description="Date the entry was last checked against its source")
    score: float = Field(description="BM25 score after boosts (higher is better; comparable within one search only)")


class SearchResult(BaseModel):
    query: str
    passages: list[Passage]
    note: str = ("Tier-1 entries are hand-checked against official sources; Tier-2 passages come from one "
                 "panchayat's citizen charter and may differ elsewhere.")


def _passage(doc: dict, score: float = 0.0) -> Passage:
    return Passage(id=doc["id"], title=doc["title"], text=doc["text"], service=doc.get("service"),
                   tier=doc.get("tier"), source=doc.get("source"), checked=doc.get("checked"), score=round(score, 4))


@mcp.tool()
def search_kb(query: Annotated[str, Field(min_length=2, max_length=500, description="The question, Malayalam or English")],
              k: Annotated[int, Field(ge=1, le=5, description="How many passages to return")] = 3,
              service: Annotated[Service | None, Field(description="Restrict to one service; default: detected from the query")] = None
              ) -> SearchResult:
    """Search the Kerala local-body services knowledge base (the help desk's own retrieval)."""
    q = query.strip()
    if not q:
        raise ValueError("query is empty")
    hits = retriever().search(q, k=k, services=[service] if service else None)
    return SearchResult(query=q, passages=[_passage(h.doc, h.bm25) for h in hits])


@mcp.tool()
def get_entry(entry_id: Annotated[str, Field(min_length=2, max_length=80, pattern=r"^[A-Za-z0-9_.\-]+$",
                                              description="Entry id, e.g. ch-marr-fee-01")]) -> Passage:
    """Fetch one knowledge-base entry by id (ids come from search_kb)."""
    for d in retriever().docs:
        if d["id"] == entry_id:
            return _passage(d)
    raise ValueError(f"no entry with id {entry_id!r}")


class Fee(BaseModel):
    kind: str
    fee_rupees: int = Field(description="The fee in rupees (for a licence: the maximum annual fee for the band)")
    rule: str = Field(description="The rule that applies, in Malayalam, as the help desk says it")
    source_ids: list[str] = Field(description="Knowledge-base entries the bands come from (see get_entry)")
    note: str | None = None


@mcp.tool()
def calculate_fee(kind: Annotated[Literal["birth_death_registration", "marriage_registration", "trade_licence"],
                                  Field(description="Which fee")],
                  days_since_event: Annotated[int | None, Field(ge=0, le=36500, description=
                                  "registration kinds: days from the birth/death or the marriage to the application")] = None,
                  investment_rupees: Annotated[float | None, Field(gt=0, le=1e12, description=
                                  "trade_licence: capital investment in rupees")] = None,
                  sector: Annotated[Literal["service", "manufacturing"] | None, Field(description=
                                  "trade_licence: service or manufacturing")] = None,
                  bpl_or_sc_st: Annotated[bool, Field(description=
                                  "marriage_registration: couple below the poverty line or SC/ST")] = False) -> Fee:
    """Compute a local-body fee from the official bands. Online/Akshaya service charges are extra."""
    if kind in ("birth_death_registration", "marriage_registration"):
        if days_since_event is None:
            raise ValueError(f"{kind} needs days_since_event")
        if kind == "birth_death_registration":
            fee, rule = fees.registration_fee(days_since_event)
            return Fee(kind=kind, fee_rupees=fee, rule=rule, source_ids=["cr-fee-01"],
                       note="Online or Akshaya applications add a 40-rupee service charge (svc-charge-01).")
        fee, rule = fees.marriage_fee(days_since_event)
        note = "Online or Akshaya applications add a service charge (svc-charge-01)."
        if bpl_or_sc_st and days_since_event <= 45:
            fee, rule = 10, "ദമ്പതികൾ ദാരിദ്ര്യരേഖയ്ക്ക് താഴെയോ പട്ടികജാതി-പട്ടികവർഗക്കാരോ ആണെങ്കിൽ ഫീസ് 10 രൂപ മാത്രം."
        elif bpl_or_sc_st:
            note += " BPL/SC/ST couples pay 10 rupees instead of 120; the late fine still applies."
        return Fee(kind=kind, fee_rupees=fee, rule=rule, source_ids=["ch-marr-fee-01"], note=note)
    if investment_rupees is None or sector is None:
        raise ValueError("trade_licence needs investment_rupees and sector")
    code = "svc" if sector == "service" else "mfg"
    fee = fees.licence_fee(investment_rupees, code)
    label = "സേവന" if code == "svc" else "നിർമ്മാണ"
    return Fee(kind=kind, fee_rupees=fee, source_ids=[f"trade-03-{code}"], note=fees.LICENCE_CAVEAT,
               rule=f"{label} മേഖലയിൽ {fees._rupees(investment_rupees)} മുതൽമുടക്കിന് പരമാവധി വാർഷിക ലൈസൻസ് ഫീസ് {fee:,} രൂപ.")


def main() -> None:
    mcp.run()          # stdio


if __name__ == "__main__":
    main()
