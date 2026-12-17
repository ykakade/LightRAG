"""Offline security review of a LightRAG Server configuration.

``lightrag-security-check`` reads the same settings ``lightrag-server`` would
(the ``.env`` file, then the process environment) and reports the ones that
leave the API open or weaken its credentials. It starts nothing, opens no
storage and sends no request, so it can run in CI or in a deployment pipeline
before the server is ever started. Full guide: ``docs/SecurityCheck.md``.

Rules for callers and for new checks:

* A finding never contains a secret. Name the setting, and the account by its
  username, never a password, key or token secret, not even a prefix of one.
* The server already refuses some settings at startup; those are reported as
  ``config-refused`` with the server's own message, not re-derived here.
* A check describes the configuration, not the deployment around it. When a
  proxy, a firewall or a TLS terminator could make a finding moot, the remedy
  says so instead of the check guessing.
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from lightrag.api.passwords import BCRYPT_PASSWORD_PREFIX

SEVERITIES = ("critical", "high", "medium", "low")
_SEVERITY_RANK = {name: rank for rank, name in enumerate(SEVERITIES)}

LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})

# Minimum lengths. 32 characters matches what the setup wizard generates for
# TOKEN_SECRET and what an HS256 key needs to resist offline cracking from any
# token the server has issued.
MIN_TOKEN_SECRET_CHARS = 32
MIN_API_KEY_CHARS = 32
WEAK_API_KEY_CHARS = 16
MIN_PLAINTEXT_PASSWORD_CHARS = 12
MAX_TOKEN_EXPIRE_HOURS = 168.0

# Representative routes of every family that reads or changes data. A
# WHITELIST_PATHS entry that matches one of them exempts that family from
# authentication. Kept to one path per behaviour so a finding names the family.
SENSITIVE_ROUTES: tuple[tuple[str, str], ...] = (
    ("/documents/upload", "document upload"),
    ("/documents", "document listing and deletion"),
    ("/documents/clear", "workspace clearing"),
    ("/query", "queries"),
    ("/query/stream", "streaming queries"),
    ("/graphs", "knowledge graph reads"),
    ("/graph/entity/edit", "knowledge graph edits"),
    ("/v1/chat/completions", "the OpenAI-compatible chat route"),
)
OLLAMA_ROUTES: tuple[str, ...] = ("/api/chat", "/api/generate")


@dataclass(frozen=True)
class Finding:
    """One configuration problem. ``setting`` names the variable to change."""

    id: str
    severity: str
    setting: str
    message: str
    remedy: str


def _whitelist_patterns(whitelist_paths: str) -> list[tuple[str, bool]]:
    """Compile WHITELIST_PATHS exactly like ``lightrag.api.utils_api`` does."""
    patterns: list[tuple[str, bool]] = []
    for entry in (whitelist_paths or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        if entry.endswith("/*"):
            patterns.append((entry[:-2], True))
        else:
            patterns.append((entry, False))
    return patterns


def _whitelisted(route: str, patterns: list[tuple[str, bool]]) -> bool:
    for pattern, is_prefix in patterns:
        if is_prefix:
            if route == pattern or route.startswith(pattern + "/"):
                return True
        elif route == pattern:
            return True
    return False


def _parse_accounts(auth_accounts: str) -> list[tuple[str, str]]:
    """``AUTH_ACCOUNTS`` as (username, password) pairs; malformed entries skipped.

    The server refuses a malformed entry at startup, which ``audit_settings``
    reports as ``config-refused``; here it is only skipped.
    """
    accounts: list[tuple[str, str]] = []
    for entry in (auth_accounts or "").split(","):
        if ":" not in entry:
            continue
        username, password = entry.split(":", 1)
        username = username.strip()
        if username and password:
            accounts.append((username, password))
    return accounts


def _normalize_prefix(value: str | None) -> str:
    """Same answer as ``config.normalize_api_prefix`` to "is there a prefix?"."""
    return (value or "").strip().rstrip("/")


def audit_settings(
    args: Any, environ: Mapping[str, str] | None = None
) -> list[Finding]:
    """Findings for a parsed server configuration, most severe first.

    ``args`` is the namespace ``lightrag.api.config.parse_args`` returns (any
    object with the same attributes works). ``environ`` supplies the settings
    uvicorn reads directly from the environment (``FORWARDED_ALLOW_IPS``); it
    defaults to ``os.environ``.
    """
    environ = os.environ if environ is None else environ
    findings: list[Finding] = []

    def add(id_: str, severity: str, setting: str, message: str, remedy: str):
        findings.append(Finding(id_, severity, setting, message, remedy))

    host = (getattr(args, "host", "") or "").strip()
    loopback = host in LOOPBACK_HOSTS
    behind_proxy = bool(_normalize_prefix(getattr(args, "api_prefix", "")))
    reachable = not loopback or behind_proxy
    where = (
        f"behind the '{args.api_prefix}' reverse-proxy prefix"
        if behind_proxy
        else f"on '{host}'"
    )

    api_key = getattr(args, "key", None) or ""
    accounts = _parse_accounts(getattr(args, "auth_accounts", "") or "")
    token_secret = getattr(args, "token_secret", None) or ""
    auth_enabled = bool(api_key or accounts)

    # --- Authentication -----------------------------------------------------
    if not auth_enabled:
        if reachable:
            add(
                "no-auth-network",
                "critical",
                "LIGHTRAG_API_KEY / AUTH_ACCOUNTS",
                f"The server listens {where} without any authentication: anyone "
                "who can reach it can upload, query, edit and delete data.",
                "Set LIGHTRAG_API_KEY, or AUTH_ACCOUNTS together with TOKEN_SECRET.",
            )
        else:
            add(
                "no-auth-loopback",
                "medium",
                "LIGHTRAG_API_KEY / AUTH_ACCOUNTS",
                f"The server is bound to loopback ('{host}') without "
                "authentication. Other hosts cannot connect, but a web page in "
                "a browser on this machine can (form posts, DNS rebinding).",
                "Set LIGHTRAG_API_KEY or AUTH_ACCOUNTS if a browser on this "
                "machine visits untrusted sites.",
            )

    # --- WHITELIST_PATHS ----------------------------------------------------
    whitelist = getattr(args, "whitelist_paths", "") or ""
    patterns = _whitelist_patterns(whitelist)
    if auth_enabled:
        exposed = [
            label for route, label in SENSITIVE_ROUTES if _whitelisted(route, patterns)
        ]
        if ("", True) in patterns:
            add(
                "whitelist-catch-all",
                "critical",
                "WHITELIST_PATHS",
                "WHITELIST_PATHS contains '/*', which exempts every route from "
                "authentication: the configured credentials protect nothing.",
                "Remove '/*'. List only the routes that must stay open, such as /health.",
            )
        elif exposed:
            add(
                "whitelist-data-routes",
                "high",
                "WHITELIST_PATHS",
                "WHITELIST_PATHS exempts routes that read or change data from "
                f"authentication: {', '.join(exposed)}.",
                "Remove those entries; keep WHITELIST_PATHS to /health (and "
                "/api/* only if Ollama clients must connect without a key).",
            )
        ollama_open = any(_whitelisted(route, patterns) for route in OLLAMA_ROUTES)
        if ollama_open and reachable and ("", True) not in patterns:
            remedy = (
                "Remove /api/* from WHITELIST_PATHS (or unset it): the routes "
                "then require LIGHTRAG_API_KEY, which Ollama clients send as "
                "'Authorization: Bearer'."
                if api_key
                else "Set LIGHTRAG_API_KEY: unless WHITELIST_PATHS lists /api "
                "explicitly, the routes then require it."
            )
            add(
                "whitelist-ollama-open",
                "high",
                "WHITELIST_PATHS",
                "The Ollama-compatible /api/chat and /api/generate routes are "
                f"exempt from authentication and reachable {where}. They call "
                "the LLM and read the knowledge base.",
                remedy,
            )

    # --- Credentials --------------------------------------------------------
    if accounts and token_secret and len(token_secret) < MIN_TOKEN_SECRET_CHARS:
        add(
            "token-secret-short",
            "high",
            "TOKEN_SECRET",
            f"TOKEN_SECRET is shorter than {MIN_TOKEN_SECRET_CHARS} characters. "
            "Anyone holding one issued token can try to recover it offline and "
            "then sign tokens for any account.",
            'Generate one with: python -c "import secrets; '
            'print(secrets.token_urlsafe(48))"',
        )

    if api_key:
        if len(api_key) < WEAK_API_KEY_CHARS:
            severity = "high"
        elif len(api_key) < MIN_API_KEY_CHARS:
            severity = "medium"
        else:
            severity = ""
        if severity:
            add(
                "api-key-short",
                severity,
                "LIGHTRAG_API_KEY",
                f"LIGHTRAG_API_KEY is shorter than {MIN_API_KEY_CHARS} "
                "characters. The server does not throttle wrong keys, so a "
                "short key can be guessed online.",
                "Use a random key of at least 32 characters, e.g. "
                'python -c "import secrets; print(secrets.token_urlsafe(32))"',
            )

    plaintext = [
        user
        for user, password in accounts
        if not password.startswith(BCRYPT_PASSWORD_PREFIX)
    ]
    weak = [
        user
        for user, password in accounts
        if not password.startswith(BCRYPT_PASSWORD_PREFIX)
        and len(password) < MIN_PLAINTEXT_PASSWORD_CHARS
    ]
    if weak:
        add(
            "password-short",
            "high",
            "AUTH_ACCOUNTS",
            f"Account(s) {', '.join(weak)} have a password shorter than "
            f"{MIN_PLAINTEXT_PASSWORD_CHARS} characters.",
            "Choose a longer password and store it hashed with lightrag-hash-password.",
        )
    if plaintext:
        add(
            "password-plaintext",
            "medium",
            "AUTH_ACCOUNTS",
            f"Account(s) {', '.join(plaintext)} store their password in "
            "plaintext, so anyone who can read the configuration can log in.",
            "Replace each password with the output of "
            "'lightrag-hash-password --username <name>'.",
        )

    shared = []
    secrets_by_name = [("LIGHTRAG_API_KEY", api_key), ("TOKEN_SECRET", token_secret)]
    secrets_by_name += [
        (f"AUTH_ACCOUNTS password of {user}", password)
        for user, password in accounts
        if not password.startswith(BCRYPT_PASSWORD_PREFIX)
    ]
    seen: dict[str, str] = {}
    for name, value in secrets_by_name:
        if not value:
            continue
        if value in seen:
            shared.append(f"{seen[value]} and {name}")
        else:
            seen[value] = name
    if shared:
        add(
            "secret-reused",
            "medium",
            "LIGHTRAG_API_KEY / TOKEN_SECRET / AUTH_ACCOUNTS",
            f"The same secret is used twice: {'; '.join(shared)}. Leaking one "
            "credential then leaks the other.",
            "Give every credential its own random value.",
        )

    expire_hours = getattr(args, "token_expire_hours", None)
    if (
        accounts
        and isinstance(expire_hours, (int, float))
        and expire_hours > MAX_TOKEN_EXPIRE_HOURS
    ):
        add(
            "token-lifetime-long",
            "low",
            "TOKEN_EXPIRE_HOURS",
            f"Login tokens stay valid for {expire_hours:g} hours. A token cannot "
            "be revoked before it expires, short of changing TOKEN_SECRET.",
            f"Use at most {MAX_TOKEN_EXPIRE_HOURS:g} hours unless longer sessions are needed.",
        )

    # --- Browser access -----------------------------------------------------
    cors = [
        o.strip()
        for o in (getattr(args, "cors_origins", "") or "").split(",")
        if o.strip()
    ]
    if "*" in cors:
        add(
            "cors-wildcard",
            "high" if not auth_enabled else "medium",
            "CORS_ORIGINS",
            "CORS_ORIGINS=* lets every web site a user visits read the API's "
            "responses"
            + (
                ", and the server has no authentication."
                if not auth_enabled
                else " when the page can supply a credential."
            ),
            "List the origins that need access instead of '*'.",
        )
    insecure_origins = [
        o
        for o in cors
        if o.startswith("http://")
        and o.split("://", 1)[1].split(":", 1)[0].split("/", 1)[0]
        not in {"localhost", "127.0.0.1", "[::1]"}
    ]
    if insecure_origins:
        add(
            "cors-cleartext-origin",
            "low",
            "CORS_ORIGINS",
            f"CORS_ORIGINS allows plain-http origin(s) {', '.join(insecure_origins)}; "
            "a network attacker can inject script into such an origin and use "
            "the access granted to it.",
            "Allow the https:// form of those origins.",
        )

    # --- Transport ----------------------------------------------------------
    ssl_enabled = bool(getattr(args, "ssl", False))
    if auth_enabled and not loopback and not behind_proxy and not ssl_enabled:
        add(
            "tls-disabled",
            "medium",
            "SSL",
            f"The server listens on '{host}' over plain HTTP, so API keys, "
            "passwords and tokens cross the network in cleartext.",
            "Set SSL=true with SSL_CERTFILE and SSL_KEYFILE, or put a "
            "TLS-terminating reverse proxy in front (then ignore this finding).",
        )
    keyfile = getattr(args, "ssl_keyfile", None)
    if ssl_enabled and keyfile:
        mode = _file_mode(keyfile)
        if mode is not None and mode & (stat.S_IRWXG | stat.S_IRWXO):
            add(
                "tls-key-permissions",
                "medium",
                "SSL_KEYFILE",
                f"The TLS private key {keyfile} is accessible to other users "
                f"(mode {oct(mode)}).",
                f"chmod 600 {keyfile}",
            )

    forwarded = (environ.get("FORWARDED_ALLOW_IPS") or "").strip()
    if "*" in [part.strip() for part in forwarded.split(",")] and reachable:
        add(
            "forwarded-trust-all",
            "high",
            "FORWARDED_ALLOW_IPS",
            "FORWARDED_ALLOW_IPS=* trusts X-Forwarded-For from any client, so "
            "a client chooses the IP the server logs and the /login rate "
            "limiter keys on.",
            "Set FORWARDED_ALLOW_IPS to the reverse proxy's address or network "
            "(CIDR is accepted).",
        )

    # --- Request size limits --------------------------------------------------
    body_limit = getattr(args, "max_request_body_bytes", None)
    if isinstance(body_limit, int) and body_limit <= 0:
        add(
            "body-limit-disabled",
            "medium",
            "MAX_REQUEST_BODY_BYTES",
            "MAX_REQUEST_BODY_BYTES=0 removes every raw request-body ceiling, "
            "including the upload ceiling derived from MAX_UPLOAD_SIZE.",
            "Unset MAX_REQUEST_BODY_BYTES to restore the default ceiling.",
        )
    max_upload = getattr(args, "max_upload_size", None)
    if hasattr(args, "max_upload_size") and not (
        isinstance(max_upload, int) and max_upload > 0
    ):
        add(
            "upload-unlimited",
            "medium",
            "MAX_UPLOAD_SIZE",
            "MAX_UPLOAD_SIZE is unlimited, so /documents/upload accepts a body "
            "of any size.",
            "Set MAX_UPLOAD_SIZE to the largest file you intend to accept.",
        )

    findings.sort(key=lambda f: _SEVERITY_RANK[f.severity])
    return findings


def audit_env_file(path: Path) -> list[Finding]:
    """Findings about the ``.env`` file itself (POSIX permissions)."""
    mode = _file_mode(path)
    if mode is None or not mode & stat.S_IROTH:
        return []
    return [
        Finding(
            "env-file-world-readable",
            "medium",
            str(path),
            f"{path} is readable by every user on this machine (mode "
            f"{oct(mode)}); it usually holds API keys and passwords.",
            f"chmod 600 {path}",
        )
    ]


def _file_mode(path: str | os.PathLike) -> int | None:
    if os.name != "posix":
        return None
    try:
        return stat.S_IMODE(os.stat(path).st_mode)
    except OSError:
        return None


def _load_server_args() -> tuple[Any | None, list[Finding]]:
    """Parse the configuration the server would use, or report its refusal."""
    from lightrag.api.config import parse_args

    try:
        return parse_args([]), []
    except (SystemExit, ValueError) as exc:
        # SystemExit(0) is argparse's --help, which parse_args([]) never asks for.
        message = str(exc) or "the configuration is invalid"
        return None, [
            Finding(
                "config-refused",
                "critical",
                "(startup)",
                f"lightrag-server would refuse to start: {message}",
                "Fix the setting named above, then run this check again.",
            )
        ]


def format_text(findings: Iterable[Finding]) -> str:
    findings = list(findings)
    if not findings:
        return "No security findings.\n"
    lines = []
    for finding in findings:
        lines.append(f"[{finding.severity.upper()}] {finding.id} ({finding.setting})")
        lines.append(f"    {finding.message}")
        lines.append(f"    Fix: {finding.remedy}")
    counts = {s: sum(f.severity == s for f in findings) for s in SEVERITIES}
    summary = ", ".join(f"{n} {s}" for s, n in counts.items() if n)
    lines.append("")
    lines.append(f"{len(findings)} finding(s): {summary}")
    return "\n".join(lines) + "\n"


def exit_code(findings: Iterable[Finding], fail_on: str) -> int:
    """1 when a finding is at least as severe as ``fail_on``; ``never`` → 0."""
    if fail_on == "never":
        return 0
    threshold = _SEVERITY_RANK[fail_on]
    return int(any(_SEVERITY_RANK[f.severity] <= threshold for f in findings))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lightrag-security-check",
        description=(
            "Report LightRAG Server settings that weaken its security. Reads "
            "the same .env and environment variables as lightrag-server; "
            "starts nothing."
        ),
    )
    parser.add_argument(
        "--env-file",
        default=".env",
        help="Configuration file to load before the environment (default: ./.env).",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the findings as JSON."
    )
    parser.add_argument(
        "--fail-on",
        choices=(*SEVERITIES, "never"),
        default="high",
        help="Exit with status 1 when a finding is at least this severe (default: high).",
    )
    return parser


def _load_with_env_file(env_path: Path) -> tuple[Any | None, list[Finding]]:
    """Parse the server configuration with ``env_path`` as its ``.env``.

    The file's values fill in only what the process environment leaves unset,
    as ``lightrag-server`` does with ``./.env``. Every other ``.env`` loader is
    switched off meanwhile (``lightrag.api.config`` loads ``./.env`` on import,
    which would otherwise mix a second file in), and the environment is put
    back afterwards.
    """
    from dotenv import dotenv_values

    added: list[str] = []
    if env_path.is_file():
        for name, value in dotenv_values(env_path).items():
            if value is not None and name not in os.environ:
                os.environ[name] = value
                added.append(name)
    previous_switch = os.environ.get("PYTHON_DOTENV_DISABLED")
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    try:
        return _load_server_args()
    finally:
        if previous_switch is None:
            del os.environ["PYTHON_DOTENV_DISABLED"]
        else:
            os.environ["PYTHON_DOTENV_DISABLED"] = previous_switch
        for name in added:
            os.environ.pop(name, None)


def main(argv: list[str] | None = None) -> int:
    options = build_parser().parse_args(argv)
    env_path = Path(options.env_file)

    args, findings = _load_with_env_file(env_path)
    if args is not None:
        findings = audit_settings(args)
    if env_path.is_file():
        findings += audit_env_file(env_path)
    findings.sort(key=lambda f: _SEVERITY_RANK[f.severity])

    if options.json:
        print(
            json.dumps(
                {
                    "findings": [asdict(f) for f in findings],
                    "counts": {
                        s: sum(f.severity == s for f in findings) for s in SEVERITIES
                    },
                },
                indent=2,
            )
        )
    else:
        sys.stdout.write(format_text(findings))
    return exit_code(findings, options.fail_on)


if __name__ == "__main__":
    raise SystemExit(main())
