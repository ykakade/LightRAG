"""Read secret-valued settings from files named by ``<NAME>_FILE``.

Docker secrets, Kubernetes secret volumes and most secret managers hand a
container its credentials as files (``/run/secrets/...``), not as environment
values. ``apply_secret_files`` lets LightRAG's secret settings follow that
convention: when ``POSTGRES_PASSWORD_FILE=/run/secrets/pg`` is set, the file's
content becomes ``POSTGRES_PASSWORD`` for the rest of the process, so the
server, its storage backends and LLM bindings read it exactly as if it had
been set directly.

Rules a caller must know:

* Only the settings in :data:`SECRET_SETTINGS` are resolved, never a name
  merely shaped like a secret: platforms inject their own ``*_FILE`` variables
  (``AWS_WEB_IDENTITY_TOKEN_FILE`` on EKS, ``AZURE_FEDERATED_TOKEN_FILE`` on
  AKS) whose files rotate and must stay files. A new secret setting is added
  to the list; ``tests/api/config/test_secret_files.py`` fails until it is.
* Setting both ``NAME`` and ``NAME_FILE`` to different values is refused:
  silently preferring one would hide which credential is live.
* A missing, unreadable, oversized, non-UTF-8 or empty file is refused, never
  skipped: a secret mount that failed must not start the server without its
  credential (or with the default one).
* Trailing CR/LF is stripped, since ``echo`` and ``kubectl create secret
  --from-file`` usually add one; every other character, spaces included, is
  kept.
* Errors and logs name the variable and the file path, never the content.
* The call is idempotent, so ``parse_args`` may run it again in-process.

See docs/SecretFiles.md for the operator documentation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import MutableMapping

from lightrag.llm_roles import ROLES
from lightrag.utils import logger

FILE_SUFFIX = "_FILE"

# The settings LightRAG reads that hold a credential. Connection URIs are
# included because they routinely embed a password.
_SERVER_SECRETS = (
    "LIGHTRAG_API_KEY",
    "TOKEN_SECRET",
    "AUTH_ACCOUNTS",
    "LLM_BINDING_API_KEY",
    "EMBEDDING_BINDING_API_KEY",
    "RERANK_BINDING_API_KEY",
    "EVAL_LLM_BINDING_API_KEY",
    "EVAL_EMBEDDING_BINDING_API_KEY",
    "PDF_DECRYPT_PASSWORD",
    "MINERU_API_TOKEN",
    "LANGFUSE_SECRET_KEY",
)
_PROVIDER_SECRETS = (
    "OPENAI_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "AZURE_EMBEDDING_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "OLLAMA_API_KEY",
    "JINA_API_KEY",
    "COHERE_API_KEY",
    "DASHSCOPE_API_KEY",
    "VOYAGE_API_KEY",
    "VOYAGEAI_API_KEY",
    "ZHIPUAI_API_KEY",
    "ZAI_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
)
_STORAGE_SECRETS = (
    "POSTGRES_PASSWORD",
    "AGE_POSTGRES_PASSWORD",
    "NEO4J_URI",
    "NEO4J_PASSWORD",
    "MEMGRAPH_URI",
    "MEMGRAPH_PASSWORD",
    "MONGO_URI",
    "REDIS_URI",
    "MILVUS_URI",
    "MILVUS_PASSWORD",
    "MILVUS_TOKEN",
    "QDRANT_API_KEY",
    "OPENSEARCH_PASSWORD",
)
SECRET_SETTINGS: frozenset[str] = frozenset(
    _SERVER_SECRETS
    + _PROVIDER_SECRETS
    + _STORAGE_SECRETS
    + tuple(f"{role.env_prefix}_LLM_BINDING_API_KEY" for role in ROLES)
)

# Larger than any credential or AUTH_ACCOUNTS list; small enough that a
# variable pointed at the wrong file (a log, a dump) fails instead of loading
# megabytes into the environment.
MAX_SECRET_FILE_BYTES = 64 * 1024


class SecretFileError(ValueError):
    """A ``<NAME>_FILE`` setting that cannot be applied."""


@dataclass(frozen=True)
class AppliedSecret:
    name: str
    path: str


def is_secret_name(name: str) -> bool:
    """Whether ``name`` may be loaded from ``<name>_FILE``."""
    return name in SECRET_SETTINGS


def _read_secret_file(name: str, path: str) -> str:
    file_var = name + FILE_SUFFIX
    try:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_SECRET_FILE_BYTES + 1)
    except FileNotFoundError:
        raise SecretFileError(f"{file_var}: file not found: {path}") from None
    except IsADirectoryError:
        raise SecretFileError(
            f"{file_var}: is a directory, not a file: {path}"
        ) from None
    except PermissionError:
        raise SecretFileError(f"{file_var}: permission denied reading {path}") from None
    except OSError as exc:
        raise SecretFileError(
            f"{file_var}: cannot read {path}: {exc.strerror or exc}"
        ) from None

    if len(raw) > MAX_SECRET_FILE_BYTES:
        raise SecretFileError(
            f"{file_var}: {path} is larger than {MAX_SECRET_FILE_BYTES} bytes; "
            "point it at the file that holds only the secret"
        )
    try:
        value = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise SecretFileError(f"{file_var}: {path} is not UTF-8 text") from None
    value = value.rstrip("\r\n")
    if not value:
        raise SecretFileError(f"{file_var}: {path} is empty")
    if "\x00" in value:
        raise SecretFileError(f"{file_var}: {path} contains a NUL byte")
    return value


def apply_secret_files(
    environ: MutableMapping[str, str] | None = None,
) -> list[AppliedSecret]:
    """Copy every ``<NAME>_FILE`` secret into ``NAME`` of ``environ``.

    ``environ`` defaults to ``os.environ``. Returns what was applied in this
    call (a no-op repeat returns it again, so callers may log the list).

    Raises:
        SecretFileError: listing every problem found, one per line, after
            checking all candidates, so an operator fixes them in one restart.
            Nothing is written to ``environ`` when any candidate fails.
    """
    env = os.environ if environ is None else environ
    resolved: dict[str, str] = {}
    applied: list[AppliedSecret] = []
    errors: list[str] = []

    for file_var in sorted(env):
        if not file_var.endswith(FILE_SUFFIX):
            continue
        name = file_var[: -len(FILE_SUFFIX)]
        if not is_secret_name(name):
            continue
        path = env.get(file_var, "").strip()
        if not path:
            # Blank reads as unset, as for every other setting (KEY= in .env).
            continue
        try:
            value = _read_secret_file(name, path)
        except SecretFileError as exc:
            errors.append(str(exc))
            continue
        current = env.get(name)
        if current and current != value:
            errors.append(
                f"{name} and {file_var} are both set to different values; "
                f"unset one of them"
            )
            continue
        resolved[name] = value
        applied.append(AppliedSecret(name=name, path=path))

    if errors:
        raise SecretFileError("\n".join(errors))

    for name, value in resolved.items():
        env[name] = value
    return applied


def apply_secret_files_or_exit() -> list[AppliedSecret]:
    """``apply_secret_files`` on ``os.environ`` for an entry point.

    A refusal becomes ``SystemExit`` carrying the variable names and paths, the
    way the server's other configuration refusals are reported.
    """
    try:
        applied = apply_secret_files()
    except SecretFileError as exc:
        raise SystemExit(f"Cannot load secret files:\n{exc}") from None
    if applied:
        logger.info(
            "Loaded secret(s) from files: "
            + ", ".join(f"{item.name} ({item.name}{FILE_SUFFIX})" for item in applied)
        )
    return applied
