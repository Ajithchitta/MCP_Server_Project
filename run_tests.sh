#!/usr/bin/env bash
# Runs each task's suite in its own directory (several tasks share module names like gateway.py).
set -u
root="$(cd "$(dirname "$0")" && pwd)"
status=0
for d in task1_mcp_server task2_mcp_gateway task3_stream_guardrail task4_router; do
  echo "=== $d"
  (cd "$root/$d" && python3 -m pytest -q 2>&1 | tail -3) || status=1
done
exit $status
