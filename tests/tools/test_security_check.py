"""lightrag-security-check: which settings produce which finding, and the CLI."""

import json
import os
from argparse import Namespace

import pytest

from lightrag.tools import security_check
from lightrag.tools.security_check import Finding, audit_settings, exit_code, main

pytestmark = pytest.mark.offline

STRONG_KEY = "k" * 40
STRONG_SECRET = "s" * 48


def _args(**overrides) -> Namespace:
    """A configuration with no findings; each test changes what it is about."""
    values = dict(
        host="127.0.0.1",
        api_prefix="",
        key=STRONG_KEY,
        auth_accounts="",
        token_secret=None,
        token_expire_hours=48.0,
        whitelist_paths="/health",
        cors_origins="",
        ssl=False,
        ssl_keyfile=None,
        max_request_body_bytes=1_048_576,
        max_upload_size=104_857_600,
    )
    values.update(overrides)
    return Namespace(**values)


def _ids(findings: list[Finding]) -> dict[str, str]:
    return {f.id: f.severity for f in findings}


def test_safe_configuration_has_no_findings():
    assert audit_settings(_args(), environ={}) == []


@pytest.mark.parametrize(
    "overrides, environ, finding_id, severity",
    [
        pytest.param(
            dict(host="0.0.0.0", key=None),
            {},
            "no-auth-network",
            "critical",
            id="no-auth-public-bind",
        ),
        pytest.param(
            dict(key=None, api_prefix="/site01"),
            {},
            "no-auth-network",
            "critical",
            id="no-auth-loopback-behind-proxy-prefix",
        ),
        pytest.param(
            dict(key=None, api_prefix="/"),
            {},
            "no-auth-loopback",
            "medium",
            id="slash-prefix-is-no-proxy",
        ),
        pytest.param(
            dict(whitelist_paths="/health,/*"),
            {},
            "whitelist-catch-all",
            "critical",
            id="whitelist-catch-all",
        ),
        pytest.param(
            dict(whitelist_paths="/health,/documents/*"),
            {},
            "whitelist-data-routes",
            "high",
            id="whitelist-documents",
        ),
        pytest.param(
            dict(host="0.0.0.0", ssl=True, whitelist_paths="/health,/api/*"),
            {},
            "whitelist-ollama-open",
            "high",
            id="ollama-open-next-to-key",
        ),
        pytest.param(
            dict(
                key=None,
                auth_accounts="admin:{bcrypt}$2b$12$x",
                token_secret="short-secret",
            ),
            {},
            "token-secret-short",
            "high",
            id="short-token-secret",
        ),
        pytest.param(dict(key="k" * 20), {}, "api-key-short", "medium", id="key-20"),
        pytest.param(dict(key="k" * 8), {}, "api-key-short", "high", id="key-8"),
        pytest.param(
            dict(auth_accounts="admin:a-long-enough-pass", token_secret=STRONG_SECRET),
            {},
            "password-plaintext",
            "medium",
            id="plaintext-password",
        ),
        pytest.param(
            dict(auth_accounts="admin:pw", token_secret=STRONG_SECRET),
            {},
            "password-short",
            "high",
            id="short-password",
        ),
        pytest.param(
            dict(auth_accounts="admin:{bcrypt}$2b$12$x", token_secret=STRONG_KEY),
            {},
            "secret-reused",
            "medium",
            id="key-reused-as-token-secret",
        ),
        pytest.param(
            dict(
                auth_accounts="admin:{bcrypt}$2b$12$x",
                token_secret=STRONG_SECRET,
                token_expire_hours=720.0,
            ),
            {},
            "token-lifetime-long",
            "low",
            id="long-token-lifetime",
        ),
        pytest.param(
            dict(key=None, cors_origins="*"),
            {},
            "cors-wildcard",
            "high",
            id="cors-wildcard-without-auth",
        ),
        pytest.param(
            dict(cors_origins="https://a.example,*"),
            {},
            "cors-wildcard",
            "medium",
            id="cors-wildcard-with-auth",
        ),
        pytest.param(
            dict(cors_origins="http://app.example:8080,http://localhost:3000"),
            {},
            "cors-cleartext-origin",
            "low",
            id="cors-http-origin",
        ),
        pytest.param(
            dict(host="0.0.0.0"), {}, "tls-disabled", "medium", id="plain-http-public"
        ),
        pytest.param(
            dict(host="0.0.0.0", ssl=True),
            {"FORWARDED_ALLOW_IPS": "10.0.0.1, *"},
            "forwarded-trust-all",
            "high",
            id="forwarded-trust-all",
        ),
        pytest.param(
            dict(max_request_body_bytes=0),
            {},
            "body-limit-disabled",
            "medium",
            id="body-limit-off",
        ),
        pytest.param(
            dict(max_upload_size=None),
            {},
            "upload-unlimited",
            "medium",
            id="upload-unlimited",
        ),
    ],
)
def test_setting_produces_finding(overrides, environ, finding_id, severity):
    findings = _ids(audit_settings(_args(**overrides), environ=environ))
    assert findings.get(finding_id) == severity, findings


@pytest.mark.parametrize(
    "overrides, environ, absent",
    [
        # The Ollama routes are only a finding when the server is reachable.
        pytest.param(
            dict(whitelist_paths="/health,/api/*"),
            {},
            "whitelist-ollama-open",
            id="ollama-open-on-loopback",
        ),
        # A segment-boundary match: /graph/* must not read as exempting /graphs.
        pytest.param(
            dict(whitelist_paths="/health,/graph/*"),
            {},
            "whitelist-data-routes:knowledge graph reads",
            id="graph-prefix-does-not-cover-graphs",
        ),
        pytest.param(
            dict(host="0.0.0.0", api_prefix="/site01"),
            {},
            "tls-disabled",
            id="tls-left-to-the-proxy",
        ),
        pytest.param(
            dict(host="0.0.0.0", ssl=True),
            {"FORWARDED_ALLOW_IPS": "10.0.0.0/8"},
            "forwarded-trust-all",
            id="forwarded-cidr",
        ),
    ],
)
def test_setting_does_not_produce_finding(overrides, environ, absent):
    finding_id, _, text = absent.partition(":")
    findings = audit_settings(_args(**overrides), environ=environ)
    matching = [f for f in findings if f.id == finding_id]
    if text:
        assert matching and text not in matching[0].message
    else:
        assert matching == []


def test_findings_never_contain_secrets():
    key = "KEY-0123456789abcdef"
    secret = "SECRET-0123456789"
    password = "PASSWORD-0123"
    findings = audit_settings(
        _args(
            host="0.0.0.0",
            key=key,
            auth_accounts=f"alice:{password},bob:{key}",
            token_secret=secret,
            whitelist_paths="/*",
            cors_origins="*",
        ),
        environ={"FORWARDED_ALLOW_IPS": "*"},
    )
    dumped = json.dumps([f.__dict__ for f in findings])
    assert {"token-secret-short", "api-key-short", "secret-reused"} <= set(
        _ids(findings)
    )
    for value in (key, secret, password, key[:8], password[:8]):
        assert value not in dumped
    assert "alice" in dumped and "bob" in dumped


@pytest.mark.parametrize(
    "severities, fail_on, expected",
    [
        ([], "low", 0),
        (["medium"], "high", 0),
        (["medium", "high"], "high", 1),
        (["critical"], "never", 0),
        (["low"], "low", 1),
    ],
)
def test_exit_code(severities, fail_on, expected):
    findings = [Finding("x", s, "S", "m", "r") for s in severities]
    assert exit_code(findings, fail_on) == expected


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_cli_reads_only_the_named_env_file(tmp_path, monkeypatch, capsys):
    """--env-file is the only .env read; the environment is restored after."""
    for name in (
        "HOST",
        "LIGHTRAG_API_KEY",
        "AUTH_ACCOUNTS",
        "TOKEN_SECRET",
        "WHITELIST_PATHS",
        "CORS_ORIGINS",
        "MAX_UPLOAD_SIZE",
        "MAX_REQUEST_BODY_BYTES",
        "FORWARDED_ALLOW_IPS",
        "LIGHTRAG_API_PREFIX",
        "SSL",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    # ./.env would make the server open on every interface; it must be ignored.
    (tmp_path / ".env").write_text("HOST=0.0.0.0\nCORS_ORIGINS=*\n")
    chosen = tmp_path / "prod.env"
    # The process environment wins over the file, as it does for the server.
    monkeypatch.setenv("CORS_ORIGINS", "https://app.example")
    chosen.write_text(f"HOST=127.0.0.1\nLIGHTRAG_API_KEY={'k' * 12}\nCORS_ORIGINS=*\n")
    chosen.chmod(0o644)

    status = main(["--env-file", str(chosen), "--json", "--fail-on", "medium"])

    report = json.loads(capsys.readouterr().out)
    severities = {f["id"]: f["severity"] for f in report["findings"]}
    assert severities == {"api-key-short": "high", "env-file-world-readable": "medium"}
    assert report["counts"] == {"critical": 0, "high": 1, "medium": 1, "low": 0}
    assert status == 1
    assert "LIGHTRAG_API_KEY" not in os.environ and "HOST" not in os.environ
    assert os.environ["CORS_ORIGINS"] == "https://app.example"


def test_cli_reports_a_configuration_the_server_refuses(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AUTH_ACCOUNTS", "admin:{bcrypt}$2b$12$x")
    monkeypatch.delenv("TOKEN_SECRET", raising=False)

    assert main(["--fail-on", "critical"]) == 1

    out = capsys.readouterr().out
    assert "[CRITICAL] config-refused" in out
    assert "TOKEN_SECRET" in out
    assert security_check.audit_env_file(tmp_path / "missing.env") == []
