"""The MCP server, through a real MCP client session (in memory, same protocol as stdio)."""
import json

import anyio
import pytest

mcp_mod = pytest.importorskip("mcp")
from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402

from helpdesk import mcp_server as S  # noqa: E402


def call(name, args):
    async def go():
        async with create_connected_server_and_client_session(S.mcp._mcp_server) as c:
            return await c.call_tool(name, args)
    return anyio.run(go)


def payload(res):
    return res.structuredContent if res.structuredContent else json.loads(res.content[0].text)


def test_lists_three_typed_tools():
    async def go():
        async with create_connected_server_and_client_session(S.mcp._mcp_server) as c:
            return await c.list_tools()
    tools = {t.name: t for t in anyio.run(go).tools}
    assert set(tools) == {"search_kb", "get_entry", "calculate_fee"}
    fee = tools["calculate_fee"].inputSchema
    assert fee["properties"]["kind"]["enum"] == ["birth_death_registration", "marriage_registration", "trade_licence"]
    assert tools["search_kb"].inputSchema["properties"]["k"]["maximum"] == 5


def test_search_finds_the_marriage_fee_entry():
    res = call("search_kb", {"query": "വിവാഹ രജിസ്ട്രേഷന് ഫീസ് എത്ര", "k": 3})
    assert not res.isError
    ids = [p["id"] for p in payload(res)["passages"]]
    assert "ch-marr-fee-01" in ids and len(ids) <= 3


def test_get_entry_and_unknown_id():
    ok = payload(call("get_entry", {"entry_id": "cr-fee-01"}))
    assert ok["id"] == "cr-fee-01" and ok["tier"] == 1 and ok["source"]
    assert call("get_entry", {"entry_id": "no-such-entry"}).isError


def test_fees_match_the_code_bands():
    assert payload(call("calculate_fee", {"kind": "birth_death_registration", "days_since_event": 25}))["fee_rupees"] == 2
    assert payload(call("calculate_fee", {"kind": "marriage_registration", "days_since_event": 60}))["fee_rupees"] == 220
    assert payload(call("calculate_fee", {"kind": "marriage_registration", "days_since_event": 10,
                                          "bpl_or_sc_st": True}))["fee_rupees"] == 10
    lic = payload(call("calculate_fee", {"kind": "trade_licence", "investment_rupees": 1.5e6, "sector": "service"}))
    assert lic["fee_rupees"] == 1000 and lic["source_ids"] == ["trade-03-svc"]


@pytest.mark.parametrize("args", [
    {"kind": "trade_licence", "investment_rupees": 5e5},                      # sector missing
    {"kind": "birth_death_registration"},                                    # days missing
    {"kind": "birth_death_registration", "days_since_event": -3},            # out of range
    {"kind": "passport_fee", "days_since_event": 3},                         # unknown kind
])
def test_invalid_fee_input_is_a_tool_error(args):
    assert call("calculate_fee", args).isError


def test_invalid_search_input_is_a_tool_error():
    assert call("search_kb", {"query": "x"}).isError
    assert call("search_kb", {"query": "ജനനം", "k": 50}).isError
    assert call("search_kb", {"query": "ജനനം", "service": "passport"}).isError
