"""SOURCE_CHECK_MAX_FILES parsing and fail-fast validation (RFC #5373)."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from lightrag.api.config import (
    initialize_config,
    parse_args,
    validate_source_check_configuration,
)
from lightrag.constants import DEFAULT_SOURCE_CHECK_MAX_FILES

pytestmark = pytest.mark.offline


def _parse(monkeypatch, value: str | None):
    monkeypatch.setattr(sys, "argv", ["lightrag-server"])
    if value is None:
        monkeypatch.delenv("SOURCE_CHECK_MAX_FILES", raising=False)
    else:
        monkeypatch.setenv("SOURCE_CHECK_MAX_FILES", value)
    return parse_args()


@pytest.mark.parametrize(
    "value, expected",
    [(None, DEFAULT_SOURCE_CHECK_MAX_FILES), ("250", 250)],
    ids=["default", "env"],
)
def test_limit_is_parsed(monkeypatch, value, expected):
    args = _parse(monkeypatch, value)
    assert args.source_check_max_files == expected
    validate_source_check_configuration(args)


@pytest.mark.parametrize("value", ["0", "-5"])
def test_non_positive_limit_refuses_to_start(monkeypatch, value):
    """There is no "disabled" value: 0 would refuse every source check."""
    args = _parse(monkeypatch, value)
    with pytest.raises(ValueError, match="SOURCE_CHECK_MAX_FILES"):
        initialize_config(args, force=True)


def test_partial_namespace_is_accepted():
    validate_source_check_configuration(SimpleNamespace())
    with pytest.raises(ValueError, match="SOURCE_CHECK_MAX_FILES"):
        validate_source_check_configuration(
            SimpleNamespace(source_check_max_files=True)
        )
