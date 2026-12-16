"""``<NAME>_FILE`` secrets: the Docker / Kubernetes secrets convention.

The unit tests pass their own environ dict; the parse_args tests use
monkeypatch.setenv on every name the loader may write, so the value it puts
into os.environ is removed again at teardown.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

from lightrag.api.config import parse_args
from lightrag.api.secret_files import (
    MAX_SECRET_FILE_BYTES,
    SECRET_SETTINGS,
    SecretFileError,
    apply_secret_files,
)

pytestmark = pytest.mark.offline


def _write(tmp_path: Path, name: str, data: bytes) -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def test_secrets_are_loaded_and_other_file_settings_are_left_alone(tmp_path):
    prompt = _write(tmp_path, "prefix.md", b"not a secret\n")
    env = {
        # Trailing CRLF is mount noise; inner and leading spaces are the secret.
        "POSTGRES_PASSWORD_FILE": _write(tmp_path, "pg", b" pa ss\r\n"),
        "TOKEN_SECRET_FILE": _write(tmp_path, "jwt", b"jwt-secret-value\n\n"),
        "MONGO_URI_FILE": _write(tmp_path, "mongo", b"mongodb://u:p@db:27017/"),
        # A *_FILE setting with its own meaning is never read as a secret.
        "USER_PROMPT_PREFIX_FILE": prompt,
        # Nor is a platform's rotating credential file, even though its name
        # looks like a secret's (EKS IRSA; the path does not exist here).
        "AWS_WEB_IDENTITY_TOKEN_FILE": str(tmp_path / "irsa-token"),
        # Role-specific keys come from the ROLES registry.
        "EXTRACT_LLM_BINDING_API_KEY_FILE": _write(tmp_path, "ex", b"role-key"),
        # Blank reads as unset, like KEY= in .env.
        "NEO4J_PASSWORD_FILE": "  ",
    }

    applied = apply_secret_files(env)

    assert env["POSTGRES_PASSWORD"] == " pa ss"
    assert env["TOKEN_SECRET"] == "jwt-secret-value"
    assert env["MONGO_URI"] == "mongodb://u:p@db:27017/"
    assert "USER_PROMPT_PREFIX" not in env
    assert "NEO4J_PASSWORD" not in env
    assert "AWS_WEB_IDENTITY_TOKEN" not in env
    assert sorted(item.name for item in applied) == [
        "EXTRACT_LLM_BINDING_API_KEY",
        "MONGO_URI",
        "POSTGRES_PASSWORD",
        "TOKEN_SECRET",
    ]
    # Idempotent: parse_args may run again in the same process, by which time
    # NAME already holds the file's content.
    assert len(apply_secret_files(env)) == 4


@pytest.mark.parametrize(
    "setup, expected",
    [
        pytest.param(lambda t: str(t / "absent"), "file not found", id="missing"),
        pytest.param(lambda t: str(t), "is a directory", id="directory"),
        pytest.param(lambda t: _write(t, "empty", b"\n"), "is empty", id="empty"),
        pytest.param(
            lambda t: _write(t, "big", b"x" * (MAX_SECRET_FILE_BYTES + 1)),
            "larger than",
            id="oversized",
        ),
        pytest.param(
            lambda t: _write(t, "bin", b"\xff\xfe"), "not UTF-8", id="not-utf8"
        ),
    ],
)
def test_an_unusable_file_is_refused_and_nothing_is_applied(tmp_path, setup, expected):
    path = setup(tmp_path)
    env = {
        "LIGHTRAG_API_KEY_FILE": path,
        "REDIS_URI_FILE": _write(tmp_path, "redis", b"redis://:pw@cache:6379"),
    }

    with pytest.raises(SecretFileError) as refused:
        apply_secret_files(env)

    message = str(refused.value)
    assert expected in message
    assert "LIGHTRAG_API_KEY_FILE" in message and path in message
    # All-or-nothing: the valid sibling is not half-applied.
    assert "REDIS_URI" not in env and "LIGHTRAG_API_KEY" not in env


def test_conflicts_and_errors_are_reported_together_without_the_secret(tmp_path):
    env = {
        "AUTH_ACCOUNTS": "admin:set-directly",
        "AUTH_ACCOUNTS_FILE": _write(tmp_path, "accounts", b"admin:from-the-file"),
        "OPENAI_API_KEY_FILE": str(tmp_path / "absent"),
    }

    with pytest.raises(SecretFileError) as refused:
        apply_secret_files(env)

    message = str(refused.value)
    assert "AUTH_ACCOUNTS and AUTH_ACCOUNTS_FILE are both set" in message
    assert "OPENAI_API_KEY_FILE: file not found" in message
    assert "from-the-file" not in message and "set-directly" not in message
    assert env["AUTH_ACCOUNTS"] == "admin:set-directly"


# Secret-shaped names the package mentions that are not credentials.
_NOT_SECRETS = {
    "POSTGRES_SSL_KEY",  # a path to the client key file, not the key
    "LANGFUSE_PUBLIC_KEY",  # public by design
}


def test_every_secret_setting_the_package_reads_can_come_from_a_file():
    """A new credential setting must be added to SECRET_SETTINGS.

    The list is explicit so that platform-injected ``*_FILE`` variables are
    never touched; this scan is what keeps it from going stale.
    """
    package = Path(__file__).resolve().parents[3] / "lightrag"
    pattern = re.compile(
        r"[\"']([A-Z][A-Z0-9_]*(?:_KEY|_PASSWORD|_SECRET|_TOKEN|_URI|_ACCOUNTS))[\"']"
    )
    found = set()
    for source in package.rglob("*.py"):
        found.update(pattern.findall(source.read_text("utf-8")))
    # The scan must see the settings it is guarding.
    assert {"POSTGRES_PASSWORD", "TOKEN_SECRET", "AUTH_ACCOUNTS"} <= found

    assert sorted(found - SECRET_SETTINGS - _NOT_SECRETS) == []
    # Every *_FILE setting the package already reads keeps its own meaning.
    assert not any(name.endswith("_FILE") for name in SECRET_SETTINGS)


@pytest.fixture
def server_env(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["lightrag-server"])
    monkeypatch.setenv("LLM_BINDING", "openai")
    # setenv (not delenv) so the value the loader writes is undone at teardown.
    monkeypatch.setenv("LIGHTRAG_API_KEY", "")
    monkeypatch.delenv("WHITELIST_PATHS", raising=False)
    monkeypatch.delenv("AUTH_ACCOUNTS", raising=False)
    return monkeypatch


def test_parse_args_reads_the_api_key_from_its_file(server_env, tmp_path):
    server_env.setenv(
        "LIGHTRAG_API_KEY_FILE", _write(tmp_path, "key", b"key-from-file\n")
    )

    args = parse_args()

    assert args.key == "key-from-file"
    # Settings derived from the key see it too.
    assert args.whitelist_paths == "/health"


def test_parse_args_refuses_to_start_on_a_broken_secret_mount(server_env, tmp_path):
    missing = str(tmp_path / "not-mounted")
    server_env.setenv("LIGHTRAG_API_KEY_FILE", missing)

    with pytest.raises(SystemExit) as refused:
        parse_args()

    assert "LIGHTRAG_API_KEY_FILE: file not found" in str(refused.value)
    assert missing in str(refused.value)


@pytest.mark.parametrize(
    "module",
    [
        "chunk_tracking_repair",
        "clean_llm_query_cache",
        "clear_storage",
        "export_graph",
        "gc_llm_cache",
        "migrate_config",
        "migrate_llm_cache",
        "migrate_mongo_doc_filter",
        "rebuild_chunk_kg_refs",
        "rebuild_vdb",
    ],
)
def test_offline_tools_load_secret_files_before_touching_storage(
    monkeypatch, tmp_path, module
):
    """A tool run beside the server must read the same secret files it does.

    A broken mount proves the loader ran first: the tool exits with its
    message instead of reaching a storage connection without the credential.
    """
    import importlib

    tool = importlib.import_module(f"lightrag.tools.{module}")
    monkeypatch.setattr(sys, "argv", [module])
    monkeypatch.setenv("POSTGRES_PASSWORD_FILE", str(tmp_path / "not-mounted"))
    # Without the loader running first, the tool would reach asyncio.run and
    # fail with AttributeError here, never with the secret-file SystemExit.
    monkeypatch.setattr(tool, "asyncio", None, raising=False)

    with pytest.raises(SystemExit) as refused:
        tool.main()

    assert "POSTGRES_PASSWORD_FILE: file not found" in str(refused.value)
