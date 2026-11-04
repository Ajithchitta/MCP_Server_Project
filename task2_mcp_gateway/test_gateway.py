import json

import httpx
import pytest

import gateway
from mock_downstream import create_mock

TOKENS = {"admin-token": "admin", "viewer-token": "viewer"}


@pytest.fixture
def mock_app():
    return create_mock()


@pytest.fixture
async def client(mock_app):
    downstream = httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app), base_url="http://downstream")
    gw = gateway.create_app("http://downstream/mcp", tokens=TOKENS, client=downstream)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw), base_url="http://gw") as c:
        yield c
    await downstream.aclose()


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def call(name: str, req_id=1) -> dict:
    return {"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": name, "arguments": {}}}


LIST = {"jsonrpc": "2.0", "id": 7, "method": "tools/list"}


# ---------------------------------------------------------------- authentication


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer nope"}, {"Authorization": "Basic abc"}, {"Authorization": "Bearer"}, {"Authorization": "admin-token"}],
)
async def test_missing_or_invalid_token_is_401_and_never_reaches_downstream(client, mock_app, headers):
    r = await client.post("/mcp", json=LIST, headers=headers)
    assert r.status_code == 401
    assert r.json()["error"]["code"] == gateway.AUTH_REQUIRED
    assert mock_app.state.received == []


async def test_bearer_scheme_is_case_insensitive(client):
    r = await client.post("/mcp", json=LIST, headers={"Authorization": "bearer viewer-token"})
    assert r.status_code == 200


# ---------------------------------------------------------------- tools/list


@pytest.mark.parametrize("token", ["admin-token", "viewer-token"])
async def test_tools_list_is_forwarded_transparently(client, mock_app, token):
    r = await client.post("/mcp", json=LIST, headers=auth(token))
    assert r.status_code == 200
    body = r.json()
    assert body["id"] == 7
    assert [t["name"] for t in body["result"]["tools"]] == ["get_status", "admin_reset_key"]
    assert [m["method"] for _, m in mock_app.state.received] == ["tools/list"]


# ---------------------------------------------------------------- tools/call authorization


async def test_viewer_blocked_from_admin_tool_without_calling_downstream(client, mock_app):
    r = await client.post("/mcp", json=call("admin_reset_key", req_id="abc-1"), headers=auth("viewer-token"))
    body = r.json()
    assert body == {
        "jsonrpc": "2.0",
        "id": "abc-1",  # request id preserved, including non-integer ids
        "error": {"code": -32001, "message": "Unauthorized Tool Call"},
    }
    assert mock_app.state.received == []


async def test_admin_can_call_admin_tool(client, mock_app):
    r = await client.post("/mcp", json=call("admin_reset_key"), headers=auth("admin-token"))
    assert r.json()["result"]["content"][0]["text"] == "ran admin_reset_key"
    assert len(mock_app.state.received) == 1


async def test_viewer_can_call_non_admin_tool(client):
    r = await client.post("/mcp", json=call("get_status"), headers=auth("viewer-token"))
    assert r.json()["result"]["content"][0]["text"] == "ran get_status"


@pytest.mark.parametrize("name", ["ADMIN_reset_key", "Admin_x", " admin_x", "admin_"])
async def test_admin_prefix_check_is_not_bypassed_by_case_or_whitespace(client, mock_app, name):
    r = await client.post("/mcp", json=call(name), headers=auth("viewer-token"))
    assert r.json()["error"]["code"] == -32001
    assert mock_app.state.received == []


async def test_name_merely_containing_admin_is_not_blocked(client):
    r = await client.post("/mcp", json=call("sysadmin_tool"), headers=auth("viewer-token"))
    assert "result" in r.json()


@pytest.mark.parametrize("params", [None, {}, {"name": 5}, {"name": None}, {"name": ["admin_x"]}, "str"])
async def test_tools_call_with_bad_params_is_invalid_params(client, mock_app, params):
    msg = {"jsonrpc": "2.0", "id": 3, "method": "tools/call"}
    if params is not None:
        msg["params"] = params
    r = await client.post("/mcp", json=msg, headers=auth("admin-token"))
    assert r.status_code == 400
    assert r.json()["error"]["code"] == -32602
    assert r.json()["id"] == 3
    assert mock_app.state.received == []


# ---------------------------------------------------------------- wire format


async def test_malformed_json_is_parse_error(client, mock_app):
    r = await client.post("/mcp", content=b"{not json", headers={**auth("admin-token"), "Content-Type": "application/json"})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == -32700
    assert r.json()["id"] is None
    assert mock_app.state.received == []


@pytest.mark.parametrize("payload", [42, "hello", None, {"id": 1}, {"jsonrpc": "1.0", "id": 1, "method": "x"}])
async def test_non_request_payloads_are_invalid_request(client, mock_app, payload):
    # content= (not json=) so that `None` is sent as the literal `null` rather than an empty body
    r = await client.post(
        "/mcp", content=json.dumps(payload), headers={**auth("admin-token"), "Content-Type": "application/json"}
    )
    assert r.json()["error"]["code"] == -32600
    assert mock_app.state.received == []


async def test_empty_batch_is_invalid_request(client):
    r = await client.post("/mcp", json=[], headers=auth("admin-token"))
    assert r.json()["error"]["code"] == -32600


async def test_blocked_notification_is_silently_dropped(client, mock_app):
    msg = {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "admin_reset_key"}}
    r = await client.post("/mcp", json=msg, headers=auth("viewer-token"))
    assert r.status_code == 202 and r.content == b""
    assert mock_app.state.received == []


async def test_request_bytes_are_forwarded_untouched_and_auth_header_stripped(client, mock_app):
    await client.post("/mcp", json=LIST, headers=auth("viewer-token"))
    headers, msg = mock_app.state.received[0]
    assert msg == LIST
    assert "authorization" not in headers
    assert headers["x-gateway-role"] == "viewer"


# ---------------------------------------------------------------- batches


async def test_mixed_batch_blocks_only_unauthorized_items_and_keeps_order(client, mock_app):
    batch = [call("get_status", 1), call("admin_reset_key", 2), LIST]
    r = await client.post("/mcp", json=batch, headers=auth("viewer-token"))
    replies = r.json()
    assert [x["id"] for x in replies] == [1, 2, 7]
    assert replies[1]["error"]["code"] == -32001
    assert "result" in replies[0] and "result" in replies[2]
    forwarded = [m.get("params", {}).get("name") or m["method"] for _, m in mock_app.state.received]
    assert forwarded == ["get_status", "tools/list"]  # admin call never reached downstream


async def test_fully_blocked_batch_never_calls_downstream(client, mock_app):
    r = await client.post("/mcp", json=[call("admin_a", 1), call("admin_b", 2)], headers=auth("viewer-token"))
    assert [x["error"]["code"] for x in r.json()] == [-32001, -32001]
    assert mock_app.state.received == []


async def test_clean_batch_is_passed_through(client):
    r = await client.post("/mcp", json=[call("get_status", 1), LIST], headers=auth("viewer-token"))
    assert [x["id"] for x in r.json()] == [1, 7]


# ---------------------------------------------------------------- downstream failure


async def test_downstream_failure_is_sanitized_502():
    def boom(request):
        raise httpx.ConnectError("secret-host.internal:9000 refused")

    down = httpx.AsyncClient(transport=httpx.MockTransport(boom))
    gw = gateway.create_app("http://secret-host.internal:9000/mcp", tokens=TOKENS, client=down)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=gw), base_url="http://gw") as c:
        r = await c.post("/mcp", json=LIST, headers=auth("viewer-token"))
    assert r.status_code == 502
    assert r.json()["error"]["code"] == gateway.DOWNSTREAM_UNAVAILABLE
    assert r.json()["id"] == 7
    assert "secret-host" not in r.text
