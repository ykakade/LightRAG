"""Run a file of questions through ``/query`` or ``/query/data``.

``lightrag batch query`` and ``lightrag batch retrieve`` read one question per
line from a JSONL file, send them with bounded concurrency, and append one JSON
record per question to an output JSONL file as each answer arrives. A run that
stops part way (Ctrl-C, a crash, a server outage) is continued with
``--resume``: questions that already have a successful record are skipped and
the ones that failed are sent again.

Everything that can be checked before the first request is checked first: the
input lines, their ids and their per-question parameters, and whether the
output file may be written. Input problems exit with code 2 and send nothing.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Awaitable, Callable, Mapping, TextIO

from lightrag_cli.client import (
    QUERY_MODES,
    RETRIEVE_MODES,
    LightRAGAPIError,
    LightRAGClient,
    LightRAGConnectionError,
    LightRAGValidationError,
    _optional_bool,
    _optional_int,
    _optional_non_empty_str,
    _optional_str_list,
    _validate_enum,
)

DEFAULT_CONCURRENCY = 2
MAX_CONCURRENCY = 32
# Failures listed in the summary on stdout; every failure is in the output file.
SUMMARY_FAILURE_LIMIT = 20

_INT = "int"
_STR = "str"
_BOOL = "bool"
_STR_LIST = "str_list"

# Parameters a question may set in its ``params`` object, per endpoint. They
# mirror the keyword arguments of LightRAGClient.query() and .retrieve().
QUERY_PARAMS: dict[str, str] = {
    "mode": "mode",
    "top_k": _INT,
    "chunk_top_k": _INT,
    "response_type": _STR,
    "hl_keywords": _STR_LIST,
    "ll_keywords": _STR_LIST,
    "user_prompt": _STR,
    "enable_rerank": _BOOL,
    "include_references": _BOOL,
    "include_chunk_content": _BOOL,
    "max_total_tokens": _INT,
}
RETRIEVE_PARAMS: dict[str, str] = {
    "mode": "mode",
    "top_k": _INT,
    "chunk_top_k": _INT,
    "hl_keywords": _STR_LIST,
    "ll_keywords": _STR_LIST,
    "enable_rerank": _BOOL,
    "max_entity_tokens": _INT,
    "max_relation_tokens": _INT,
    "max_total_tokens": _INT,
}
ENDPOINT_PARAMS: dict[str, dict[str, str]] = {
    "query": QUERY_PARAMS,
    "retrieve": RETRIEVE_PARAMS,
}
ENDPOINT_MODES: dict[str, tuple[str, ...]] = {
    "query": QUERY_MODES,
    "retrieve": RETRIEVE_MODES,
}
ENDPOINT_PATHS: dict[str, str] = {"query": "/query", "retrieve": "/query/data"}

Clock = Callable[[], float]
Progress = Callable[[str], None]


@dataclass(frozen=True)
class BatchItem:
    """One question of the input file, validated."""

    id: str
    query: str
    params: dict[str, Any]
    line: int


def _check_param(endpoint: str, name: str, value: Any, where: str) -> Any:
    kind = ENDPOINT_PARAMS[endpoint].get(name)
    if kind is None:
        allowed = ", ".join(sorted(ENDPOINT_PARAMS[endpoint]))
        raise LightRAGValidationError(
            f"{where}: unknown parameter {name!r} for batch {endpoint} "
            f"(allowed: {allowed})"
        )
    try:
        if kind == "mode":
            return _validate_enum(value, name, ENDPOINT_MODES[endpoint])
        if kind == _INT:
            return _optional_int(value, name)
        if kind == _STR:
            return _optional_non_empty_str(value, name)
        if kind == _BOOL:
            return _optional_bool(value, name)
        return _optional_str_list(value, name, strip=False)
    except LightRAGValidationError as exc:
        raise LightRAGValidationError(f"{where}: {exc}") from exc


def _row_text(row: Mapping[str, Any], keys: tuple[str, ...], where: str) -> Any:
    present = [k for k in keys if k in row]
    if len(present) > 1:
        raise LightRAGValidationError(f"{where}: give only one of {', '.join(present)}")
    return row[present[0]] if present else None


def parse_batch_lines(
    lines: list[str], endpoint: str, *, source: str = "input"
) -> list[BatchItem]:
    """Validate the input lines into questions; raise on the first problem.

    A line is a JSON object with the question in ``query`` (or ``question``),
    an optional ``id`` (or ``question_id``; default: the line number) and an
    optional ``params`` object of per-question parameters. Other keys, such as
    an expected answer, are ignored. A line may also be a bare JSON string.
    Blank lines are skipped.
    """
    items: list[BatchItem] = []
    seen: dict[str, int] = {}
    for number, raw_line in enumerate(lines, start=1):
        text = raw_line.strip()
        if not text:
            continue
        where = f"{source} line {number}"
        try:
            row = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LightRAGValidationError(f"{where}: not valid JSON: {exc}") from exc
        if isinstance(row, str):
            row = {"query": row}
        if not isinstance(row, dict):
            raise LightRAGValidationError(
                f"{where}: expected a JSON object or string, got {type(row).__name__}"
            )
        query = _row_text(row, ("query", "question"), where)
        if not isinstance(query, str) or not query.strip():
            raise LightRAGValidationError(
                f"{where}: 'query' (or 'question') must be a non-empty string"
            )
        raw_id = _row_text(row, ("id", "question_id"), where)
        if raw_id is None:
            item_id = str(number)
        elif isinstance(raw_id, bool) or not isinstance(raw_id, (str, int)):
            raise LightRAGValidationError(f"{where}: 'id' must be a string or integer")
        else:
            item_id = str(raw_id)
            if not item_id.strip():
                raise LightRAGValidationError(f"{where}: 'id' must not be blank")
        if item_id in seen:
            raise LightRAGValidationError(
                f"{where}: duplicate id {item_id!r} (first on line {seen[item_id]})"
            )
        seen[item_id] = number
        raw_params = row.get("params", {})
        if raw_params is None:
            raw_params = {}
        if not isinstance(raw_params, dict):
            raise LightRAGValidationError(f"{where}: 'params' must be a JSON object")
        params: dict[str, Any] = {}
        for name, value in raw_params.items():
            checked = _check_param(endpoint, name, value, where)
            if checked is not None:
                params[name] = checked
        items.append(BatchItem(id=item_id, query=query, params=params, line=number))
    if not items:
        raise LightRAGValidationError(f"{source} has no questions")
    return items


def read_input_lines(path: str, stdin: TextIO | None) -> list[str]:
    """Read the input file (``-`` for stdin) as UTF-8 lines."""
    if path == "-":
        if stdin is None:
            raise LightRAGValidationError("stdin is unavailable for batch input -")
        raw = getattr(stdin, "buffer", None)
        if raw is None:
            return stdin.read().splitlines()
        data = raw.read()
    else:
        try:
            data = Path(path).read_bytes()
        except OSError as exc:
            raise LightRAGValidationError(f"Cannot read {path}: {exc}") from exc
    try:
        return data.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError as exc:
        raise LightRAGValidationError(f"{path} is not valid UTF-8: {exc}") from exc


def load_completed(output: Path) -> tuple[list[str], set[str], int]:
    """Read an earlier run's output: the lines to keep and their ids.

    Successful records are kept. Error records, and a line cut short by an
    interrupted write, are dropped so their questions run again.
    """
    try:
        text = output.read_text(encoding="utf-8")
    except FileNotFoundError:
        return [], set(), 0
    except (OSError, UnicodeDecodeError) as exc:
        raise LightRAGValidationError(f"Cannot read {output}: {exc}") from exc
    kept: list[str] = []
    done: set[str] = set()
    dropped = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            dropped += 1
            continue
        if (
            isinstance(record, dict)
            and record.get("status") == "ok"
            and isinstance(record.get("id"), str)
            and record["id"] not in done
        ):
            done.add(record["id"])
            kept.append(line)
        else:
            dropped += 1
    return kept, done, dropped


def _rewrite_atomically(output: Path, lines: list[str]) -> None:
    """Replace ``output`` with ``lines`` so a crash cannot lose kept records."""
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{output.name}.", suffix=".tmp", dir=output.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            for line in lines:
                handle.write(line + "\n")
        os.replace(tmp_name, output)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _output_has_records(output: Path) -> bool:
    try:
        return output.stat().st_size > 0
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise LightRAGValidationError(f"Cannot access {output}: {exc}") from exc


def validate_concurrency(value: int | None) -> int:
    concurrency = DEFAULT_CONCURRENCY if value is None else value
    if not 1 <= concurrency <= MAX_CONCURRENCY:
        raise LightRAGValidationError(
            f"--concurrency must be between 1 and {MAX_CONCURRENCY}"
        )
    return concurrency


def _elapsed_ms(start: float, clock: Clock) -> float:
    elapsed = (clock() - start) * 1000
    return round(elapsed, 1) if math.isfinite(elapsed) else 0.0


async def run_batch(
    client: LightRAGClient,
    *,
    endpoint: str,
    input_path: str,
    output_path: str,
    defaults: Mapping[str, Any],
    concurrency: int | None,
    resume: bool,
    stdin: TextIO | None,
    progress: Progress,
    clock: Clock = time.monotonic,
) -> tuple[dict[str, Any], int]:
    """Run the batch; return the summary and the exit code (1 if any failed).

    ``defaults`` holds the parameters given on the command line; a question's
    own ``params`` override them.
    """
    if endpoint not in ENDPOINT_PARAMS:
        raise LightRAGValidationError(f"Unsupported batch endpoint: {endpoint}")
    workers = validate_concurrency(concurrency)
    items = parse_batch_lines(
        read_input_lines(input_path, stdin),
        endpoint,
        source="stdin" if input_path == "-" else input_path,
    )
    output = Path(output_path)
    if output.exists() and not output.is_file():
        raise LightRAGValidationError(f"--output is not a regular file: {output}")
    if not output.parent.is_dir():
        raise LightRAGValidationError(
            f"--output directory does not exist: {output.parent}"
        )

    done: set[str] = set()
    if resume:
        kept, done, dropped = load_completed(output)
        if dropped or output.exists():
            # Drop error records and torn lines now, so the file ends up with
            # one record per question once the retried ones are appended.
            _rewrite_atomically(output, kept)
        if dropped:
            progress(f"resume: dropped {dropped} failed or unreadable record(s)")
    elif _output_has_records(output):
        raise LightRAGValidationError(
            f"{output} already has records; pass --resume to continue that run "
            "or choose another --output"
        )

    pending = [item for item in items if item.id not in done]
    skipped = len(items) - len(pending)
    if skipped:
        progress(f"resume: skipping {skipped} question(s) already answered")

    call: Callable[..., Awaitable[dict[str, Any]]] = (
        client.query if endpoint == "query" else client.retrieve
    )
    succeeded = 0
    failures: list[dict[str, Any]] = []
    finished = 0
    started = clock()
    queue: asyncio.Queue[BatchItem] = asyncio.Queue()
    for item in pending:
        queue.put_nowait(item)

    with output.open("a", encoding="utf-8", newline="\n") as sink:

        def write(record: dict[str, Any]) -> None:
            # One write and a flush per record: an interrupted run leaves
            # every finished answer on disk for --resume.
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            sink.flush()

        async def worker() -> None:
            nonlocal succeeded, finished
            while True:
                try:
                    item = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                params = {**defaults, **item.params}
                record: dict[str, Any] = {
                    "id": item.id,
                    "query": item.query,
                    "endpoint": ENDPOINT_PATHS[endpoint],
                }
                if item.params:
                    record["params"] = item.params
                t0 = clock()
                try:
                    response = await call(item.query, **params)
                except (
                    LightRAGAPIError,
                    LightRAGConnectionError,
                    LightRAGValidationError,
                ) as exc:
                    record.update(status="error", elapsed_ms=_elapsed_ms(t0, clock))
                    if isinstance(exc, LightRAGAPIError):
                        record["http_status"] = exc.status
                    record["error"] = str(exc)
                    failures.append({"id": item.id, "error": str(exc)})
                    outcome = "error"
                else:
                    record.update(
                        status="ok",
                        elapsed_ms=_elapsed_ms(t0, clock),
                        response=response,
                    )
                    succeeded += 1
                    outcome = "ok"
                write(record)
                finished += 1
                progress(
                    f"[{finished}/{len(pending)}] {outcome} {item.id} "
                    f"({record['elapsed_ms'] / 1000:.1f}s)"
                )

        await asyncio.gather(*(worker() for _ in range(min(workers, len(pending)))))

    summary: dict[str, Any] = {
        "endpoint": ENDPOINT_PATHS[endpoint],
        "input": input_path,
        "output": str(output),
        "total": len(items),
        "skipped": skipped,
        "succeeded": succeeded,
        "failed": len(failures),
        "concurrency": workers,
        "elapsed_seconds": round(max(clock() - started, 0.0), 3),
        "failures": failures[:SUMMARY_FAILURE_LIMIT],
    }
    if len(failures) > SUMMARY_FAILURE_LIMIT:
        summary["failures_truncated"] = True
    return summary, 1 if failures else 0
