"""Account session limit configuration."""

import pytest

from lightrag.api.config import parse_args


@pytest.mark.offline
@pytest.mark.parametrize("value", [None, "0", "28800", "-1", "8h"])
def test_token_max_session_seconds(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("TOKEN_MAX_SESSION_SECONDS", raising=False)
    else:
        monkeypatch.setenv("TOKEN_MAX_SESSION_SECONDS", value)

    if value in ("-1", "8h"):
        with pytest.raises(SystemExit, match="TOKEN_MAX_SESSION_SECONDS"):
            parse_args([])
    else:
        assert parse_args([]).token_max_session_seconds == int(value or 0)
