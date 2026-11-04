"""Task 1: MCP server with strict Pydantic validation over stdio.

Rules this file follows:
  * stdout is reserved for JSON-RPC. Nothing here ever calls print(); all
    logging goes through the `logging` module, bound to stderr.
  * Invalid tool arguments produce a real JSON-RPC error (-32602 Invalid
    params), not an isError tool result.
"""

from __future__ import annotations

import logging
import math
import sys
from typing import Annotated, Any

import anyio
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import McpError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator

# --- logging: stderr only -------------------------------------------------
logging.basicConfig(
    stream=sys.stderr,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
log = logging.getLogger("customer-mcp")

INVALID_PARAMS = -32602
METHOD_NOT_FOUND = -32601

CustomerId = Annotated[str, StringConstraints(pattern=r"^CUST-[0-9]{5}$")]


class GetCustomerRecordArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    customer_id: CustomerId


class TriggerRefundArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    customer_id: CustomerId
    amount: float = Field(gt=0, allow_inf_nan=False)
    reason: Annotated[str, StringConstraints(min_length=10)]

    @field_validator("amount", mode="before")
    @classmethod
    def _no_bool(cls, v: Any) -> Any:
        # bool is a subclass of int; True would otherwise slip through as 1.0.
        if isinstance(v, bool):
            raise ValueError("amount must be a number, not a boolean")
        if isinstance(v, int):
            return float(v)
        return v

    @field_validator("reason")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if len(v.strip()) < 10:
            raise ValueError("reason must contain at least 10 non-whitespace characters")
        return v


TOOLS: dict[str, tuple[type[BaseModel], str]] = {
    "get_customer_record": (GetCustomerRecordArgs, "Fetch a customer record by ID (CUST-XXXXX)."),
    "trigger_refund": (TriggerRefundArgs, "Trigger a refund for a customer."),
}

# Fake data store.
CUSTOMERS = {
    "CUST-00001": {"name": "Ada Lovelace", "plan": "pro", "balance": 120.50},
    "CUST-00002": {"name": "Alan Turing", "plan": "free", "balance": 0.0},
}


def _tool_schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    schema["additionalProperties"] = False
    return schema


async def on_list_tools(_: types.ListToolsRequest) -> types.ServerResult:
    """Low-level handler so this works with the official mcp 1.x SDK."""
    return types.ServerResult(
        types.ListToolsResult(
            tools=[
                types.Tool(name=name, description=desc, inputSchema=_tool_schema(model))
                for name, (model, desc) in TOOLS.items()
            ]
        )
    )


def _format_errors(exc: ValidationError) -> list[dict[str, str]]:
    return [
        {"field": ".".join(str(p) for p in e["loc"]) or "<root>", "problem": e["msg"], "type": e["type"]}
        for e in exc.errors()
    ]


def _invalid_params(message: str, data: dict[str, Any] | None = None) -> McpError:
    return McpError(types.ErrorData(code=INVALID_PARAMS, message=message, data=data))


async def on_call_tool(request: types.CallToolRequest) -> types.ServerResult:
    params = request.params
    entry = TOOLS.get(params.name)
    if entry is None:
        log.warning("unknown tool requested: %r", params.name)
        raise _invalid_params(f"Unknown tool: {params.name}")

    model, _ = entry
    try:
        args = model.model_validate(params.arguments or {})
    except ValidationError as exc:
        details = _format_errors(exc)
        log.info("validation failed for %s: %s", params.name, details)
        raise _invalid_params(f"Invalid arguments for {params.name}", {"errors": details}) from None

    if isinstance(args, GetCustomerRecordArgs):
        record = CUSTOMERS.get(args.customer_id)
        if record is None:
            return types.ServerResult(_text_result(f"No customer found with id {args.customer_id}", is_error=True))
        return types.ServerResult(_text_result(f"{args.customer_id}: {record}"))

    assert isinstance(args, TriggerRefundArgs)
    if args.customer_id not in CUSTOMERS:
        return types.ServerResult(_text_result(f"No customer found with id {args.customer_id}", is_error=True))
    if not math.isfinite(args.amount):  # defence in depth; the model already rejects this
        raise _invalid_params("amount must be finite")
    log.info("refund accepted customer=%s amount=%.2f", args.customer_id, args.amount)
    return types.ServerResult(_text_result(f"Refund of {args.amount:.2f} queued for {args.customer_id}"))


def _text_result(text: str, *, is_error: bool = False) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], isError=is_error)


def build_server() -> Server:
    server = Server("customer-mcp", version="1.0.0")
    # Register handlers directly. The decorator helper converts exceptions into
    # isError results; this assessment intentionally returns JSON-RPC -32602.
    server.request_handlers[types.ListToolsRequest] = on_list_tools
    server.request_handlers[types.CallToolRequest] = on_call_tool
    return server


async def main() -> None:
    server = build_server()
    log.info("starting customer-mcp on stdio")
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    anyio.run(main)
