# AI Field Developer Assessment

Four local Python implementations for MCP tools and gateways. The project has no required cloud account or API key: its tests use mocks.

## One-time setup

### Prerequisites

- Git
- Python 3.11 or newer

### Clone and install

Replace `<repository-url>` with the GitHub HTTPS or SSH URL. These commands work from any directory and on any operating system with a POSIX-compatible terminal.

```bash
git clone <repository-url>
cd assessment                     # or the directory created by git clone

# Create and activate an isolated environment.
python3 -m venv .venv
source .venv/bin/activate         # Windows PowerShell: .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Activate this environment in every new Terminal window before running a task:

```bash
source .venv/bin/activate
```

## Run all automated checks

```bash
./run_tests.sh
```

Expected result:

| Task | Expected result |
| --- | --- |
| 1 — MCP server | `49 passed` |
| 2 — MCP security gateway | `35 passed` |
| 3 — streaming PII guardrail | `52 passed` |
| 4 — SQLite rate limiter and fallback router | `64 passed` |

The runner enters each task folder before pytest because Tasks 2 and 3 both contain a module named `gateway.py`.

## Task 1 — MCP server over stdio

Run the test suite:

```bash
cd task1_mcp_server
python -m pytest -q
```

Start the server manually:

```bash
python server.py
```

It will appear idle in Terminal. This is correct: stdio MCP servers wait for an MCP client and must not receive manually typed text or blank lines.

### Connect Task 1 to Claude Desktop

Edit the Claude Desktop configuration file. On macOS it is:

```text
~/Library/Application Support/Claude/claude_desktop_config.json
```

Inside the existing top-level `mcpServers` object, add the entry below. Replace `<absolute-path-to-repository>` with the full path to the cloned repository, for example `/Users/your-name/projects/assessment`.

```json
"customer-service": {
  "command": "<absolute-path-to-repository>/.venv/bin/python",
  "args": [
    "<absolute-path-to-repository>/task1_mcp_server/server.py"
  ]
}
```

Save, quit Claude Desktop completely with `Cmd+Q`, then reopen it. Do not separately start `server.py`; Claude starts it. In a new Claude chat, test:

```text
Use get_customer_record with customer_id CUST-00001.
```

Then validate rejection of bad input:

```text
Use trigger_refund with customer_id CUST-00001, amount -5, and reason "Duplicate charge on invoice".
```

The second request must return JSON-RPC error `-32602`.

## Task 2 — MCP security gateway

Task 2 is HTTP-based. Use three Terminal windows, each with the virtual environment activated.

**Terminal 1: start the mock downstream MCP server**

```bash
cd task2_mcp_gateway
uvicorn mock_downstream:create_mock --factory --host 127.0.0.1 --port 9000
```

**Terminal 2: start the gateway**

```bash
cd task2_mcp_gateway
DOWNSTREAM_URL=http://127.0.0.1:9000/mcp \
uvicorn gateway:app --host 127.0.0.1 --port 8080
```

**Terminal 3: verify authorization**

List tools as a viewer; the gateway forwards this request:

```bash
curl -s http://127.0.0.1:8080/mcp \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer viewer-token" \
  -d '{"jsonrpc":"2.0","id":1,"method":"tools/list"}'
```

Call an admin tool as a viewer; the gateway must block it:

```bash
curl -s http://127.0.0.1:8080/mcp \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer viewer-token" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"admin_reset_key","arguments":{}}}'
```

Expected error: `{"code":-32001,"message":"Unauthorized Tool Call"}`.

Call the same tool as an admin; it should be forwarded:

```bash
curl -s http://127.0.0.1:8080/mcp \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer admin-token" \
  -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"admin_reset_key","arguments":{}}}'
```

Expected text: `ran admin_reset_key`.

Run automated checks from `task2_mcp_gateway`:

```bash
python -m pytest -q
```

## Task 3 — Streaming PII-redaction gateway

The smoke test starts both a slow mock provider and the gateway, then proves that output streams and that split e-mail/SSN values are redacted:

```bash
cd task3_stream_guardrail
python smoke_streaming.py
```

Expected final line:

```text
OK: PII redacted and output streamed incrementally
```

Run all Task 3 checks:

```bash
python -m pytest -q
```

To run the gateway against an actual OpenAI-compatible streaming provider:

```bash
UPSTREAM_URL=http://127.0.0.1:9100/v1/chat/completions \
uvicorn gateway:app --host 127.0.0.1 --port 8081
```

The provider must be running separately at `UPSTREAM_URL` and return server-sent events.

## Task 4 — SQLite rate limiter and model fallback router

Run the full Task 4 test suite:

```bash
cd task4_router
python -m pytest -q
```

Start its HTTP gateway:

```bash
LIMITER_DB="$PWD/limiter.sqlite3" \
uvicorn app:app --host 127.0.0.1 --port 8082
```

Check that the server and on-disk SQLite limiter start:

```bash
curl http://127.0.0.1:8082/healthz
```

Expected response:

```json
{"status":"ok"}
```

The completion endpoint requires a bearer tenant key:

```bash
curl http://127.0.0.1:8082/v1/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer tenant-demo-key" \
  -d '{"prompt":"Summarize rate limiting in one sentence.","max_tokens":100}'
```

For real completions, configure live OpenAI-compatible provider URLs before starting the gateway:

```bash
PRIMARY_URL=http://127.0.0.1:9201/v1/completions \
FALLBACK_URL=http://127.0.0.1:9202/v1/completions \
LIMITER_DB="$PWD/limiter.sqlite3" \
uvicorn app:app --host 127.0.0.1 --port 8082
```

Without providers at those URLs, `/healthz` still works and completion requests safely return a sanitized upstream error. The Task 4 suite is the full local proof of 429 and timeout failover because it uses controllable mock providers.

## Implementation notes

- Task 1 uses the official `mcp` SDK over stdio. Logs are written only to stderr; stdout contains JSON-RPC messages.
- Task 2 maps demo bearer tokens `admin-token` and `viewer-token` to roles. Production code should verify JWT/OIDC tokens rather than use the static registry.
- Task 3 detects e-mail addresses, SSNs, and Luhn-valid payment card numbers while retaining only bounded stream state.
- Task 4 uses SQLite WAL and `BEGIN IMMEDIATE` for atomic token reservation. It falls back after a primary 429, timeout, 5xx, or network failure, and returns sanitized gateway errors.
