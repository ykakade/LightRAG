"""Exercise the actual handler configurations used by both server launchers."""

import json
import logging
import logging.config
import os
import runpy
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from tests.api.test_startup_errors import restored_loggers

pytestmark = pytest.mark.offline


@pytest.mark.parametrize("launcher", ["uvicorn", "gunicorn"])
def test_json_logs(launcher, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["lightrag-server"])
    from lightrag.api import lightrag_server
    from lightrag.api.utils_api import internal_server_error, stream_error_message

    monkeypatch.setenv("LOG_DIR", str(tmp_path))
    monkeypatch.setenv("LIGHTRAG_LOG_FORMAT", "JSON")
    log_file = tmp_path / lightrag_server.DEFAULT_LOG_FILENAME
    with restored_loggers(
        "uvicorn",
        "uvicorn.access",
        "uvicorn.error",
        "gunicorn",
        "gunicorn.error",
        "gunicorn.access",
        "lightrag",
    ):
        if launcher == "gunicorn":
            # Gunicorn loads the settings once, then recreates worker handlers.
            config = runpy.run_path(
                str(Path(lightrag_server.__file__).with_name("gunicorn_config.py"))
            )
            logging.config.dictConfig(config["logconfig_dict"])
            logging.getLogger("gunicorn.error").info("master")
            assert json.loads(log_file.read_text())["message"] == "master"
            config["post_fork"](None, None)
        else:
            lightrag_server.configure_logging()

        capsys.readouterr()
        access = logging.getLogger("uvicorn.access")
        for path in ("/health", "/query?token=secret"):
            access.info('%s - "%s %s HTTP/%s" %d', "localhost", "GET", path, "1.1", 200)
        logging.getLogger("lightrag").info(
            "loaded %s", "文档", extra={"private": object()}
        )
        try:
            raise ValueError("first\nsecond")
        except ValueError as exc:
            detail = internal_server_error(exc).detail
            stream = stream_error_message(exc, "stream")

    lines = log_file.read_text(encoding="utf-8").splitlines()
    if launcher == "gunicorn":
        lines = lines[1:]
    assert lines == capsys.readouterr().err.splitlines()
    request, message, error, streamed = map(json.loads, lines)
    assert request["path"] == "/query" and request["status"] == 200
    assert request["method"] == "GET" and "secret" not in lines[0]
    assert message["message"] == "loaded 文档" and "private" not in message
    assert message["pid"] == os.getpid() and message["logger"] == "lightrag"
    assert datetime.fromisoformat(message["timestamp"]).utcoffset() == timedelta(0)
    assert error["level"] == "ERROR" and error["error_id"] in detail
    assert streamed["error_id"] in stream
    assert "ValueError: first\nsecond" in streamed["exception"]


def test_log_format_selection(monkeypatch):
    from lightrag.api.log_format import json_logs_enabled

    monkeypatch.delenv("LIGHTRAG_LOG_FORMAT", raising=False)
    assert not json_logs_enabled()
    monkeypatch.setenv("LIGHTRAG_LOG_FORMAT", "jsno")
    with pytest.raises(ValueError, match="LIGHTRAG_LOG_FORMAT"):
        json_logs_enabled()
