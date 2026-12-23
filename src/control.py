"""Shared JSON-line TCP control protocol."""

import asyncio
import json

NODE_PORT = 9100
CLI_PORT = 9101
METRICS_PORT = 9099
STREAM_LIMIT = 4 * 1024 * 1024
DEFAULT_LAB_NET = "172.30.64.0/22"


class ControlError(Exception):
    pass


def message_bytes(message: dict) -> bytes:
    return (json.dumps(message, separators=(",", ":"), ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")


async def read_message(reader: asyncio.StreamReader) -> dict:
    try:
        line = await reader.readline()
        if not line:
            raise EOFError("TCP control connection closed")
        if not line.endswith(b"\n"):
            raise ControlError("incomplete JSON line")
        message = json.loads(line.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        raise ControlError(f"invalid JSON line: {exc}") from exc
    if not isinstance(message, dict):
        raise ControlError("expected a JSON object")
    return message


async def write_message(writer: asyncio.StreamWriter, message: dict, *, drain: bool = True) -> None:
    writer.write(message_bytes(message))
    if drain:
        await writer.drain()
