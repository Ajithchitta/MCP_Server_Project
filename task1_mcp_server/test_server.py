"""Black-box tests: spawn the server as a subprocess and speak raw JSON-RPC over stdio."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

SERVER = str(Path(__file__).with_name("server.py"))
INVALID_PARAMS = -32602


class Client:
    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, SERVER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self.stdout_lines: list[str] = []
        self._id = 0
        self.request(
            "initialize",
            {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "pytest", "version": "0"}},
        )
        self.notify("notifications/initialized")

    def _write(self, raw: str) -> None:
        assert self.proc.stdin
        self.proc.stdin.write(raw + "\n")
        self.proc.stdin.flush()

    def notify(self, method: str, params: dict | None = None) -> None:
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._write(json.dumps(msg))

    def request(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        msg = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            msg["params"] = params
        self._write(json.dumps(msg))
        return self._read()

    def _read(self) -> dict:
        assert self.proc.stdout
        line = self.proc.stdout.readline()
        assert line, "server closed stdout unexpectedly"
        self.stdout_lines.append(line)
        return json.loads(line)

    def call(self, name: str, arguments: dict | None) -> dict:
        params: dict = {"name": name}
        if arguments is not None:
            params["arguments"] = arguments
        return self.request("tools/call", params)

    def close(self) -> tuple[list[str], str]:
        assert self.proc.stdin and self.proc.stdout and self.proc.stderr
        self.proc.stdin.close()
        rest = self.proc.stdout.read()
        if rest:
            self.stdout_lines.extend(rest.splitlines(keepends=True))
        self.proc.wait(timeout=10)
        return self.stdout_lines, self.proc.stderr.read()


@pytest.fixture
def client():
    c = Client()
    yield c
    if c.proc.poll() is None:
        c.close()


# --- stdout isolation -------------------------------------------------------


def test_stdout_is_pure_jsonrpc_and_logs_go_to_stderr(client: Client):
    client.request("tools/list")
    client.call("get_customer_record", {"customer_id": "CUST-00001"})
    client.call("trigger_refund", {"customer_id": "bad", "amount": 1, "reason": "x"})  # triggers a log line
    stdout_lines, stderr = client.close()

    assert stdout_lines, "expected responses on stdout"
    for line in stdout_lines:
        msg = json.loads(line)  # every stdout line must parse as JSON
        assert msg["jsonrpc"] == "2.0", line
        assert "result" in msg or "error" in msg or "method" in msg, line
    assert "customer-mcp" in stderr  # logs exist, and they are on stderr
    assert "validation failed" in stderr


# --- protocol compliance ------------------------------------------------------


def test_lists_both_tools_with_strict_schemas(client: Client):
    resp = client.request("tools/list")
    tools = {t["name"]: t for t in resp["result"]["tools"]}
    assert set(tools) == {"get_customer_record", "trigger_refund"}
    for t in tools.values():
        assert t["inputSchema"]["additionalProperties"] is False


def test_valid_get_customer_record(client: Client):
    resp = client.call("get_customer_record", {"customer_id": "CUST-00001"})
    assert resp["result"]["isError"] is False
    assert "Ada Lovelace" in resp["result"]["content"][0]["text"]


def test_valid_refund(client: Client):
    resp = client.call(
        "trigger_refund", {"customer_id": "CUST-00001", "amount": 25.5, "reason": "Duplicate charge on invoice"}
    )
    assert resp["result"]["isError"] is False
    assert "25.50" in resp["result"]["content"][0]["text"]


def test_integer_amount_is_accepted(client: Client):
    resp = client.call("trigger_refund", {"customer_id": "CUST-00001", "amount": 10, "reason": "Duplicate charge"})
    assert resp["result"]["isError"] is False


def test_unknown_customer_is_tool_error_not_protocol_error(client: Client):
    resp = client.call("get_customer_record", {"customer_id": "CUST-99999"})
    assert "error" not in resp
    assert resp["result"]["isError"] is True


def test_unknown_tool_is_jsonrpc_error(client: Client):
    resp = client.call("delete_everything", {})
    assert resp["error"]["code"] == INVALID_PARAMS


# --- validation edge cases ------------------------------------------------------

BAD_IDS = [
    "cust-00001",  # wrong case
    "CUST-0001",  # too short
    "CUST-000001",  # too long
    "CUST-ABCDE",  # letters
    "CUST-00001\n",  # trailing newline must not slip past a `$` anchor
    " CUST-00001",
    "CUST-00001 ",
    "",
    "CUST_00001",
]


@pytest.mark.parametrize("bad_id", BAD_IDS)
def test_bad_customer_ids_rejected_on_both_tools(client: Client, bad_id: str):
    r1 = client.call("get_customer_record", {"customer_id": bad_id})
    assert r1["error"]["code"] == INVALID_PARAMS
    r2 = client.call("trigger_refund", {"customer_id": bad_id, "amount": 5, "reason": "valid reason text"})
    assert r2["error"]["code"] == INVALID_PARAMS


@pytest.mark.parametrize("bad_id", [None, 12345, ["CUST-00001"], {"id": "CUST-00001"}, True])
def test_non_string_customer_id_rejected(client: Client, bad_id):
    resp = client.call("get_customer_record", {"customer_id": bad_id})
    assert resp["error"]["code"] == INVALID_PARAMS


@pytest.mark.parametrize("amount", [0, -1, -0.01, "10", None, True, False, [], {}])
def test_bad_amounts_rejected(client: Client, amount):
    resp = client.call("trigger_refund", {"customer_id": "CUST-00001", "amount": amount, "reason": "valid reason text"})
    assert resp["error"]["code"] == INVALID_PARAMS, amount


def test_nan_and_infinity_amounts_rejected(client: Client):
    # json.dumps emits bare NaN / Infinity tokens, which Python-based servers parse leniently.
    for token in ("NaN", "Infinity", "-Infinity"):
        client._id += 1
        raw = (
            '{"jsonrpc":"2.0","id":%d,"method":"tools/call","params":{"name":"trigger_refund",'
            '"arguments":{"customer_id":"CUST-00001","amount":%s,"reason":"valid reason text"}}}' % (client._id, token)
        )
        client._write(raw)
        resp = client._read()
        assert "error" in resp, token
        assert resp["error"]["code"] in (INVALID_PARAMS, -32700), token


@pytest.mark.parametrize("reason", ["", "short", "123456789", "          ", "   a   b  ", None, 1234567890, ["long enough"]])
def test_bad_reasons_rejected(client: Client, reason):
    resp = client.call("trigger_refund", {"customer_id": "CUST-00001", "amount": 5, "reason": reason})
    assert resp["error"]["code"] == INVALID_PARAMS, reason


def test_reason_of_exactly_ten_chars_accepted(client: Client):
    resp = client.call("trigger_refund", {"customer_id": "CUST-00001", "amount": 5, "reason": "0123456789"})
    assert resp["result"]["isError"] is False


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"customer_id": "CUST-00001"},
        {"customer_id": "CUST-00001", "amount": 5},
        {"amount": 5, "reason": "valid reason text"},
        {"customer_id": "CUST-00001", "amount": 5, "reason": "valid reason text", "extra": "nope"},
        None,
    ],
)
def test_missing_or_extra_fields_rejected(client: Client, args):
    resp = client.call("trigger_refund", args)
    assert resp["error"]["code"] == INVALID_PARAMS


def test_extra_field_rejected_on_get_customer_record(client: Client):
    resp = client.call("get_customer_record", {"customer_id": "CUST-00001", "admin": True})
    assert resp["error"]["code"] == INVALID_PARAMS


def test_error_data_names_the_offending_fields(client: Client):
    resp = client.call("trigger_refund", {"customer_id": "nope", "amount": -1, "reason": "x"})
    fields = {e["field"] for e in resp["error"]["data"]["errors"]}
    assert fields == {"customer_id", "amount", "reason"}


def test_server_survives_bad_input_and_keeps_serving(client: Client):
    client.call("trigger_refund", {"customer_id": "bad"})
    resp = client.call("get_customer_record", {"customer_id": "CUST-00002"})
    assert resp["result"]["isError"] is False
