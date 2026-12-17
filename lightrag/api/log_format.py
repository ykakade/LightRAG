"""Shared output format for the API server's logging handlers."""

import json
import logging
import os
from datetime import datetime, timezone


def json_logs_enabled() -> bool:
    value = os.getenv("LIGHTRAG_LOG_FORMAT", "text").strip().lower()
    if value not in ("text", "json"):
        raise ValueError("LIGHTRAG_LOG_FORMAT must be text or json")
    return value == "json"


class JsonLogFormatter(logging.Formatter):
    """Emit one JSON object per record. Never serialize arbitrary record extras."""

    def format(self, record: logging.LogRecord) -> str:
        event = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "pid": record.process,
        }
        # Uvicorn includes the query string in its request target. Building
        # the message from the fields keeps it out of both the message and path.
        if (
            record.name == "uvicorn.access"
            and isinstance(record.args, tuple)
            and len(record.args) == 5
        ):
            client, method, target, version, status = record.args
            event.update(
                message="HTTP request",
                client=client,
                method=method,
                path=target.partition("?")[0],
                http_version=version,
                status=status,
            )
        else:
            event["message"] = record.getMessage()
        if hasattr(record, "error_id"):
            event["error_id"] = record.error_id
        if record.exc_info:
            event["exception"] = self.formatException(record.exc_info)
        elif record.exc_text:
            event["exception"] = record.exc_text
        if record.stack_info:
            event["stack"] = self.formatStack(record.stack_info)
        return json.dumps(event, ensure_ascii=False)
