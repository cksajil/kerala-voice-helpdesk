"""ReAct agent (v1.1, Phase 3): the same Gemma model decides which tool to call, instead of the keyword router.

Opt-in: HELPDESK_ENGINE=react (API and eval; the Space keeps REPLY_ENGINE=helpdesk). Same tools as the router:
  kb_search(query)                     the retriever (top 2 passages, as text)
  fee(kind, days | investment, sector) helpdesk/fees.py bands (registration delay, marriage delay, licence)
  weather(place, day)                  tools.weather (Open-Meteo, 68 towns)
  news(district)                       tools.news (RSS)
Each step is one LLM call that must return one JSON action; the JSON schema is enforced by llama.cpp's grammar
(response_format), so replies always parse. At most MAX_TOOLS tool calls; after that the model must answer or
decline. Recorded per turn: llm_calls, tool_calls, tool_errors (bad_args, unknown_tool, repeat, max_tools,
bad_json). A LangGraph graph (agent <-> tool) so eval.run_heldout times it per node like the router.
"""
from __future__ import annotations

import json
import logging
import os
from typing import TypedDict

from langgraph.graph import END, StateGraph

from . import fees, llm, tools
from .graph import REFUSAL, SCOPE, clean_answer
from .intent import fix_asr
from .retriever import Retriever

log = logging.getLogger(__name__)
MAX_TOOLS = int(os.getenv("HELPDESK_REACT_MAX_TOOLS", "3"))
STEP_TOKENS = int(os.getenv("HELPDESK_REACT_STEP_TOKENS", "160"))

SYSTEM = (
    "You are a voice help desk for Kerala local-body (panchayat and municipality) services, plus today's weather "
    "and news in Kerala. The user writes in Malayalam. Reply with ONE JSON object and nothing else.\n"
    "Tools:\n"
    '- {"action": "kb_search", "query": "<short Malayalam search query>"}: official answers about panchayat services '
    "(certificates, registration of birth, death and marriage, licences, permits, building tax, pensions, RTI ...).\n"
    '- {"action": "fee", "kind": "birth_death_registration" | "marriage_registration", "days": <days since the event>} '
    'or {"action": "fee", "kind": "trade_licence", "investment_rupees": <number>, "sector": "service" | "manufacturing"}: '
    "exact fee arithmetic. Use it when the question gives a delay or an investment amount.\n"
    '- {"action": "weather", "place": "<town or district>", "day": "today" | "tomorrow"}\n'
    '- {"action": "news", "district": "<district or empty for Kerala>"}\n'
    "To finish:\n"
    '- {"action": "answer", "text": "<1-2 short, simple Malayalam sentences>"}: use ONLY facts from the tool '
    "results; copy numbers exactly.\n"
    '- {"action": "decline"}: the question is not about panchayat or municipality services, weather or news, or the '
    "tool results do not contain the answer.\n"
    f"Call at most {MAX_TOOLS} tools. Never answer a service question without a tool result."
)

ACTIONS = ["kb_search", "fee", "weather", "news", "answer", "decline"]
SCHEMA = {"type": "object", "properties": {
    "action": {"type": "string", "enum": ACTIONS},
    "query": {"type": "string"}, "kind": {"type": "string", "enum": ["birth_death_registration", "marriage_registration", "trade_licence"]},
    "days": {"type": "number"}, "investment_rupees": {"type": "number"},
    "sector": {"type": "string", "enum": ["service", "manufacturing"]},
    "place": {"type": "string"}, "day": {"type": "string", "enum": ["today", "tomorrow"]},
    "district": {"type": "string"}, "text": {"type": "string"}},
    "required": ["action"]}
FINAL_SCHEMA = {**SCHEMA, "properties": {**SCHEMA["properties"], "action": {"type": "string", "enum": ["answer", "decline"]}}}


class State(TypedDict, total=False):
    query: str
    messages: list
    action: dict
    tool_calls: int
    llm_calls: int
    tool_errors: list
    seen: list
    answer: str
    refused: bool
    route: str
    route_by: str
    tool: str
    sources: list
    trace: list


def _route_of(action: str) -> str:
    return {"kb_search": "service_faq", "fee": "service_faq", "weather": "weather", "news": "news"}.get(action, "other")


def build_react(retriever: Retriever | None = None):
    retriever = retriever or Retriever()

    def agent(s: State) -> State:
        msgs = s.get("messages") or [{"role": "system", "content": SYSTEM},
                                     {"role": "user", "content": "Question: " + fix_asr(s["query"], snap=False)}]
        calls = s.get("tool_calls", 0)
        schema = FINAL_SCHEMA if calls >= MAX_TOOLS else SCHEMA
        errs = list(s.get("tool_errors") or [])
        try:
            raw = llm.chat_json(msgs, schema, max_tokens=STEP_TOKENS)
            act = json.loads(raw)
        except (json.JSONDecodeError, TypeError, ValueError) as e:
            errs.append("bad_json")
            log.warning("react: unparsable step: %s", e)
            act = {"action": "decline"}
        msgs = msgs + [{"role": "assistant", "content": json.dumps(act, ensure_ascii=False)}]
        return {"messages": msgs, "action": act, "llm_calls": s.get("llm_calls", 0) + 1, "tool_errors": errs,
                "trace": (s.get("trace") or []) + [act]}

    def tool(s: State) -> State:
        act, errs, seen = s["action"], list(s.get("tool_errors") or []), list(s.get("seen") or [])
        name = act.get("action")
        key = json.dumps(act, sort_keys=True, ensure_ascii=False)
        out: dict = {"tool_calls": s.get("tool_calls", 0) + 1}
        if not s.get("route"):
            out["route"] = _route_of(name)
        if key in seen:
            errs.append("repeat")
            obs = "error: you already called this tool with these arguments; answer or decline now"
        else:
            seen.append(key)
            try:
                obs, srcs = _run_tool(name, act, retriever)
                if srcs:
                    out["sources"] = srcs
            except ValueError as e:
                errs.append("bad_args")
                obs = f"error: {e}"
            except Exception as e:          # live tools: network failures
                errs.append("tool_failed")
                log.warning("react tool %s failed: %s: %s", name, type(e).__name__, e)
                obs = "error: the tool is unavailable right now"
        msgs = s["messages"] + [{"role": "user", "content": f"Tool result ({name}): {obs}"}]
        return {**out, "messages": msgs, "tool_errors": errs, "seen": seen}

    def finish(s: State) -> State:
        act = s.get("action") or {}
        errs = list(s.get("tool_errors") or [])
        route = s.get("route") or "other"
        if act.get("action") == "answer" and (act.get("text") or "").strip():
            text, refused = clean_answer(act["text"])
            if not refused:
                return {"answer": text, "refused": False, "route": route, "route_by": "react", "tool": "react"}
        if act.get("action") not in ("answer", "decline"):
            errs.append("max_tools")
        return {"answer": REFUSAL if s.get("tool_calls") else SCOPE, "refused": True, "route": route,
                "route_by": "react", "tool": "react", "tool_errors": errs}

    def next_step(s: State) -> str:
        name = (s.get("action") or {}).get("action")
        if name in ("answer", "decline"):
            return "finish"
        if s.get("tool_calls", 0) >= MAX_TOOLS:
            return "finish" if s.get("llm_calls", 0) > MAX_TOOLS else "agent_final"
        return "tool"

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("agent_final", agent)       # the forced last step (answer or decline only)
    g.add_node("tool", tool)
    g.add_node("finish", finish)
    g.set_entry_point("agent")
    g.add_conditional_edges("agent", next_step, {"tool": "tool", "finish": "finish", "agent_final": "agent_final"})
    g.add_edge("tool", "agent")
    g.add_edge("agent_final", "finish")
    g.add_edge("finish", END)
    return g.compile()


def _run_tool(name: str, act: dict, retriever: Retriever) -> tuple[str, list]:
    if name == "kb_search":
        q = (act.get("query") or "").strip()
        if len(q) < 2:
            raise ValueError("kb_search needs a query")
        hits = retriever.search(q, k=2)
        if not hits:
            return "no results", []
        text = "\n".join(f"[{h.doc['id']}] {h.doc['title']}: {h.doc['text']}" for h in hits)
        return text, [{"id": h.doc["id"], "title": h.doc["title"]} for h in hits]
    if name == "fee":
        kind = act.get("kind")
        if kind in ("birth_death_registration", "marriage_registration"):
            days = act.get("days")
            if not isinstance(days, (int, float)) or days < 0 or days > 36500:
                raise ValueError(f"{kind} needs days (0-36500)")
            fee, rule = (fees.registration_fee if kind == "birth_death_registration" else fees.marriage_fee)(float(days))
            ids = ["cr-fee-01"] if kind == "birth_death_registration" else ["ch-marr-fee-01"]
            return f"{fee} രൂപ. {rule}", [{"id": i, "title": i} for i in ids]
        if kind == "trade_licence":
            amt, sector = act.get("investment_rupees"), act.get("sector")
            if not isinstance(amt, (int, float)) or amt <= 0 or sector not in ("service", "manufacturing"):
                raise ValueError("trade_licence needs investment_rupees > 0 and sector")
            code = "svc" if sector == "service" else "mfg"
            fee = fees.licence_fee(float(amt), code)
            return f"maximum annual licence fee {fee} രൂപ ({sector}). {fees.LICENCE_CAVEAT}", [{"id": f"trade-03-{code}", "title": ""}]
        raise ValueError("fee needs kind")
    if name == "weather":
        place = (act.get("place") or "").strip()
        day = "നാളെ" if act.get("day") == "tomorrow" else "ഇന്ന്"
        w = tools.weather(f"{place} {day} കാലാവസ്ഥ")
        return w["text"], []
    if name == "news":
        n = tools.news(f"{act.get('district') or ''} വാർത്ത")
        return n["text"], []
    raise ValueError(f"unknown tool {name}")
