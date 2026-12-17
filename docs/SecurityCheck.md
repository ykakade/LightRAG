# Security configuration check

`lightrag-security-check` reviews a LightRAG Server configuration for settings that leave the API open or weaken its credentials. It reads the same settings as `lightrag-server` (an `.env` file, then the process environment), starts nothing, opens no storage and sends no request. Run it on a workstation before a deployment, in CI against the deployment's `.env`, or in a container entrypoint before the server starts.

```bash
# In the directory that holds .env, like lightrag-server
lightrag-security-check

# Another file, JSON output, and fail on medium findings or worse
lightrag-security-check --env-file /etc/lightrag/prod.env --json --fail-on medium
```

| Option | Meaning |
| --- | --- |
| `--env-file PATH` | Configuration file to load (default `./.env`). Only this file is read; the process environment still takes precedence over it, as it does for the server. |
| `--json` | Print `{"findings": [...], "counts": {...}}` instead of text. Each finding has `id`, `severity`, `setting`, `message` and `remedy`. |
| `--fail-on LEVEL` | Exit with status 1 when a finding is at least `critical`, `high` (default), `medium` or `low`; `never` always exits 0. |

A finding never contains a secret: it names the setting, and an account by its username, never a password, API key or token secret.

## Checks

"Reachable" means the server is bound to a non-loopback address, or `LIGHTRAG_API_PREFIX` is set (the prefix exists to be served behind a reverse proxy). This is the rule the startup banner uses.

| ID | Severity | Reported when |
| --- | --- | --- |
| `config-refused` | critical | `lightrag-server` would refuse to start with this configuration (for example `AUTH_ACCOUNTS` without `TOKEN_SECRET`). The message is the server's own. |
| `no-auth-network` | critical | Neither `LIGHTRAG_API_KEY` nor `AUTH_ACCOUNTS` is set and the server is reachable. |
| `no-auth-loopback` | medium | No authentication on a loopback bind: a browser on the same machine can still reach the API (form posts, DNS rebinding). |
| `whitelist-catch-all` | critical | Authentication is configured but `WHITELIST_PATHS` contains `/*`, which exempts every route. |
| `whitelist-data-routes` | high | `WHITELIST_PATHS` exempts a route that reads or changes data (`/documents`, `/query`, `/graphs`, `/graph/...`, `/v1/...`). |
| `whitelist-ollama-open` | high | The Ollama-compatible `/api/*` routes are exempt from authentication on a reachable server that has authentication configured. |
| `token-secret-short` | high | `AUTH_ACCOUNTS` is set and `TOKEN_SECRET` is shorter than 32 characters, so it can be attacked offline from any issued token. |
| `api-key-short` | high / medium | `LIGHTRAG_API_KEY` is shorter than 16 / 32 characters. The server does not throttle wrong keys. |
| `password-short` | high | A plaintext `AUTH_ACCOUNTS` password is shorter than 12 characters. |
| `password-plaintext` | medium | An `AUTH_ACCOUNTS` password is stored without the `{bcrypt}` prefix. Generate entries with `lightrag-hash-password --username <name>`. |
| `secret-reused` | medium | Two of `LIGHTRAG_API_KEY`, `TOKEN_SECRET` and the plaintext passwords are equal. |
| `token-lifetime-long` | low | `TOKEN_EXPIRE_HOURS` exceeds 168 hours; a token cannot be revoked before it expires except by changing `TOKEN_SECRET`. |
| `cors-wildcard` | high / medium | `CORS_ORIGINS` contains `*` (high without authentication). |
| `cors-cleartext-origin` | low | `CORS_ORIGINS` lists an `http://` origin other than localhost. |
| `tls-disabled` | medium | Authentication is configured, the server binds a non-loopback address without `SSL=true`, and no `LIGHTRAG_API_PREFIX` suggests a proxy. Ignore it when a TLS-terminating proxy fronts the server. |
| `tls-key-permissions` | medium | `SSL_KEYFILE` is readable or writable by group or others (POSIX). |
| `forwarded-trust-all` | high | `FORWARDED_ALLOW_IPS` contains `*` on a reachable server, so clients choose the IP the server logs and the `/login` limiter keys on. Set it to the proxy's address or network instead. |
| `body-limit-disabled` | medium | `MAX_REQUEST_BODY_BYTES=0` turns off every request-body ceiling. |
| `upload-unlimited` | medium | `MAX_UPLOAD_SIZE` is unlimited. |
| `env-file-world-readable` | medium | The `.env` file is readable by every user on the machine (POSIX). |

## Limits

The check reads configuration only. It does not see a reverse proxy, a firewall or a network policy in front of the server, so a finding such as `tls-disabled` or `no-auth-network` can be moot in a deployment that handles it elsewhere; the remedy says when that applies. It does not validate bcrypt hashes or measure the strength of a hashed password, and it does not replace the per-route documentation in [LightRAG-API-Server.md](LightRAG-API-Server.md#api-key-and-authentication).
