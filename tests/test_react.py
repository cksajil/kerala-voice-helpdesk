"""The ReAct engine with a scripted model: tool dispatch, validation, limits and error accounting."""
import json

import pytest

from helpdesk import llm
from helpdesk.react import MAX_TOOLS, build_react
from helpdesk.retriever import Retriever


@pytest.fixture(scope="module")
def retr():
    return Retriever(dense=False)


def script(monkeypatch, steps):
    seen = []

    def fake(messages, schema, max_tokens=160, temperature=0.0):
        seen.append((messages, schema))
        return json.dumps(steps[min(len(seen), len(steps)) - 1], ensure_ascii=False)
    monkeypatch.setattr(llm, "chat_json", fake)
    return seen


def test_kb_search_then_answer(monkeypatch, retr):
    calls = script(monkeypatch, [{"action": "kb_search", "query": "വിവാഹ രജിസ്ട്രേഷൻ ഫീസ്"},
                                 {"action": "answer", "text": "45 ദിവസത്തിനകം 120 രൂപ."}])
    s = build_react(retr).invoke({"query": "വിവാഹം രജിസ്റ്റർ ചെയ്യാൻ എത്ര രൂപ"})
    assert s["answer"].startswith("45") and not s["refused"] and s["route"] == "service_faq"
    assert s["llm_calls"] == 2 and s["tool_calls"] == 1 and not s.get("tool_errors")
    assert any(x["id"] == "ch-marr-fee-01" for x in s["sources"])
    assert "Tool result (kb_search)" in calls[1][0][-1]["content"]


def test_fee_tool_uses_the_code_bands(monkeypatch, retr):
    calls = script(monkeypatch, [{"action": "fee", "kind": "marriage_registration", "days": 60},
                                 {"action": "answer", "text": "220 രൂപ."}])
    s = build_react(retr).invoke({"query": "x"})
    assert "220 രൂപ" in calls[1][0][-1]["content"] and s["sources"][0]["id"] == "ch-marr-fee-01"


def test_bad_args_are_counted_and_reported_to_the_model(monkeypatch, retr):
    calls = script(monkeypatch, [{"action": "fee", "kind": "trade_licence"}, {"action": "decline"}])
    s = build_react(retr).invoke({"query": "x"})
    assert s["tool_errors"] == ["bad_args"] and s["refused"]
    assert "error:" in calls[1][0][-1]["content"]


def test_repeat_and_tool_limit(monkeypatch, retr):
    same = {"action": "kb_search", "query": "ജനനം"}
    calls = script(monkeypatch, [same, same, {"action": "kb_search", "query": "മരണം"}, {"action": "decline"}])
    s = build_react(retr).invoke({"query": "x"})
    assert s["tool_calls"] == MAX_TOOLS == 3 and "repeat" in s["tool_errors"]
    assert s["llm_calls"] == 4 and calls[-1][1]["properties"]["action"]["enum"] == ["answer", "decline"]


def test_direct_decline_off_topic(monkeypatch, retr):
    script(monkeypatch, [{"action": "decline"}])
    s = build_react(retr).invoke({"query": "ബിരിയാണി ഉണ്ടാക്കുന്നതെങ്ങനെ"})
    assert s["refused"] and s["route"] == "other" and s["llm_calls"] == 1 and not s.get("tool_calls")
