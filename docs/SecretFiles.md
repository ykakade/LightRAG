# Loading Secrets from Files (`<NAME>_FILE`)

LightRAG Server can read any secret setting from a file instead of from the
environment. Set `<NAME>_FILE` to the file's path and the server uses the
file's content as `<NAME>`:

```bash
POSTGRES_PASSWORD_FILE=/run/secrets/postgres_password
LIGHTRAG_API_KEY_FILE=/run/secrets/lightrag_api_key
TOKEN_SECRET_FILE=/run/secrets/jwt_secret
```

This is the convention used by the official PostgreSQL, MySQL and Redis images.
It lets Docker secrets, Kubernetes secret volumes, Vault Agent, and other tools
that deliver credentials as files supply LightRAG's credentials, without
copying them into `.env`, a compose file or a pod spec. There, `docker inspect`,
`kubectl get pod -o yaml` and anyone who can read the file would see them.

## Which settings

These settings can be loaded from a file:

| Area | Settings |
| --- | --- |
| Server | `LIGHTRAG_API_KEY`, `TOKEN_SECRET`, `AUTH_ACCOUNTS`, `PDF_DECRYPT_PASSWORD`, `MINERU_API_TOKEN`, `LANGFUSE_SECRET_KEY` |
| LLM, embedding and rerank bindings | `LLM_BINDING_API_KEY`, `EMBEDDING_BINDING_API_KEY`, `RERANK_BINDING_API_KEY`, the role keys `EXTRACT_`, `KEYWORD_`, `QUERY_` and `VLM_LLM_BINDING_API_KEY`, and `EVAL_LLM_BINDING_API_KEY`, `EVAL_EMBEDDING_BINDING_API_KEY` |
| Provider SDK keys | `OPENAI_API_KEY`, `AZURE_OPENAI_API_KEY`, `AZURE_EMBEDDING_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `OLLAMA_API_KEY`, `JINA_API_KEY`, `COHERE_API_KEY`, `DASHSCOPE_API_KEY`, `VOYAGE_API_KEY`, `VOYAGEAI_API_KEY`, `ZHIPUAI_API_KEY`, `ZAI_API_KEY`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` |
| Storage | `POSTGRES_PASSWORD`, `AGE_POSTGRES_PASSWORD`, `NEO4J_URI`, `NEO4J_PASSWORD`, `MEMGRAPH_URI`, `MEMGRAPH_PASSWORD`, `MONGO_URI`, `REDIS_URI`, `MILVUS_URI`, `MILVUS_PASSWORD`, `MILVUS_TOKEN`, `QDRANT_API_KEY`, `OPENSEARCH_PASSWORD` |

Connection URIs are on the list because they often contain a password.

The list is explicit on purpose. Other `*_FILE` variables keep their own meaning
and are never read as secrets. That includes LightRAG's own settings, such as
`USER_PROMPT_PREFIX_FILE`, and variables a platform injects, such as
`AWS_WEB_IDENTITY_TOKEN_FILE` on EKS or `AZURE_FEDERATED_TOKEN_FILE` on AKS.
Those files rotate, so their SDKs must keep reading the file.

## Rules

- **The file holds only the value.** A trailing newline (`\n` or `\r\n`) is
  removed, because `echo` and `kubectl create secret --from-file` usually add
  one. All other characters are kept, including spaces.
- **Set one, not both.** If `NAME` and `NAME_FILE` are both set and the values
  differ, the server does not start, because it cannot know which credential
  you meant. A blank `NAME_FILE=` counts as unset.
- **A broken mount stops the server.** The server refuses to start if the file
  is missing, is a directory, cannot be read, is empty, is not UTF-8 text, or
  is larger than 64 KiB. It reports every such problem in one message, so you
  can fix them all before the next restart. It never falls back to a default
  credential. The message names the variable and the path, never the content.
- **Readable by the server's user.** The official image runs as uid 1000.
  Docker Compose secrets are mounted mode `0444`, and Kubernetes secret volumes
  default to `0644`, so both work unchanged. If you restrict the mode, make sure
  uid 1000 can still read the file.
- At startup the server logs the names it loaded, for example
  `Loaded secret(s) from files: POSTGRES_PASSWORD (POSTGRES_PASSWORD_FILE)`.

## Where it applies

Secret files are read when the server parses its configuration, before
anything else reads a setting. The loaded value is visible to everything in the
server process: authentication, the LLM, embedding and rerank bindings, and every
storage backend. With Gunicorn, the master loads them before it starts the
workers, so every worker sees the same values.

The offline tools that connect to storage read the same files before they do
anything else, so a tool run in the server's container or pod finds the same
credentials: `lightrag-rebuild-vdb`, `lightrag-clear-storage`,
`lightrag-export-graph`, `lightrag-migrate-config`, `lightrag-migrate-llm-cache`,
`lightrag-clean-llmqc`, `lightrag-gc-llm-cache`, `lightrag-repair-chunk-tracking`,
`lightrag-rebuild-chunk-kg-refs` and `lightrag-migrate-mongo-doc-filter`.

## Docker Compose example

```yaml
services:
  lightrag:
    image: ghcr.io/hkuds/lightrag:latest
    env_file: .env
    environment:
      LIGHTRAG_API_KEY_FILE: /run/secrets/lightrag_api_key
      POSTGRES_PASSWORD_FILE: /run/secrets/postgres_password
    secrets:
      - lightrag_api_key
      - postgres_password

secrets:
  lightrag_api_key:
    file: ./secrets/lightrag_api_key.txt
  postgres_password:
    file: ./secrets/postgres_password.txt
```

Remove `LIGHTRAG_API_KEY` and `POSTGRES_PASSWORD` from `.env` when you move
them to files, or give them the same values, otherwise the server refuses to
start.

## Kubernetes example

```yaml
containers:
  - name: lightrag
    env:
      - name: POSTGRES_PASSWORD_FILE
        value: /var/run/secrets/lightrag/postgres-password
      - name: LIGHTRAG_API_KEY_FILE
        value: /var/run/secrets/lightrag/api-key
    volumeMounts:
      - name: lightrag-secrets
        mountPath: /var/run/secrets/lightrag
        readOnly: true
volumes:
  - name: lightrag-secrets
    secret:
      secretName: lightrag
      items:
        - key: postgres-password
          path: postgres-password
        - key: api-key
          path: api-key
```

When the Secret changes, Kubernetes updates the mounted file, but the server
keeps the value it read at startup. Restart the pod to use the new value.
