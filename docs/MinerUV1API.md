# MinerU 4.x `/v1/tasks` support (`MINERU_API_MODE=v1`)

MinerU 4.1 replaced the self-hosted HTTP API. The `/tasks` routes that `MINERU_API_MODE=local` calls are gone. The 4.0 `/v1/uploads` and `/v1/parse/jobs` routes are gone too: they return 404 since 4.1. The current protocol is `/v1/tasks`. `MINERU_API_MODE=v1` speaks that protocol. The `local` and `official` modes are unchanged.

## Configuration

```bash
MINERU_API_MODE=v1
MINERU_V1_ENDPOINT=http://127.0.0.1:8000   # base URL, without /v1
# MINERU_V1_API_KEY=                       # only if the service has an API key
# MINERU_V1_TIER=                          # flash | basic | standard | advanced
# MINERU_V1_OCR_MODE=auto                  # auto | txt | ocr
# MINERU_PAGE_RANGES=                      # e.g. 1-3,5 (forwarded as page_range)
```

- `MINERU_V1_ENDPOINT` may include a reverse-proxy path prefix (`https://gw.example/mineru`). Startup fails if it ends in `/v1` or `/v1/tasks`, because the client appends `/v1/tasks` itself.
- If `MINERU_V1_TIER` is empty, the request carries no tier and the service picks its default. An unknown tier or OCR mode fails at startup.
- The per-file `page_range` hint (`x.[mineru(page_range=1-3,page_range=5)].pdf`) works as in `official` mode. The `local_parse_method` hint is rejected, because the `/v1/tasks` API has no such option. Use `MINERU_V1_OCR_MODE` instead.
- The shared `MINERU_POLL_INTERVAL_SECONDS` / `MINERU_MAX_POLLS` budget applies. `MINERU_LANGUAGE`, `MINERU_ENABLE_TABLE` and `MINERU_ENABLE_FORMULA` are not sent, because the protocol has no such fields.

## Protocol flow

1. `POST {endpoint}/v1/tasks` with a one-file JSON manifest: `file_name`, `bytes` and `sha256sum`, plus `ocr_mode`, `output_formats: ["default"]`, and `tier` / `page_range` when set.
2. If the file in the response is `waiting-file` and has an `upload` link, `PUT` the bytes to `upload.url` with `upload.headers` and `Content-Length`. If the server already has a file with the same hash, it skips the upload. The file is then past `waiting-file` and has no link, and the client uploads nothing.
3. Poll `GET {endpoint}/v1/tasks/{task_id}` until the task status is `completed`, `partial`, `failed` or `canceled`.
4. If the file is `completed`, stream-download its `result_url` under the shared result-bundle size and time limits. Any other end state fails the parse with the server's `error.code: error.message`.

Service-returned URLs (the upload link and `result_url`) may be relative. They are resolved against the endpoint, and anything that is not HTTP(S) is refused. Redirects are not followed.

## Authentication

`MINERU_V1_API_KEY` goes out as `Authorization: Bearer <key>` only to URLs whose scheme, host and port match `MINERU_V1_ENDPOINT`. The create and poll requests always match. An upload link or `result_url` on another origin, such as a signed object-storage URL, gets no key. The upload link and the result URL never appear in error messages, because a signed URL carries its own credential.

## Result bundle normalization

The `default` result ZIP of MinerU 4.x contains `markdown.md`, `middle_json.json`, `structured_content.json` and `images/`. It has no `content_list.json`. The IR builder, the raw-bundle cache and the manifest all expect a root `content_list.json`. So after extraction the client converts `structured_content.json` into one (`lightrag/parser/external/mineru/structured_content.py`) and leaves the original files in place.

The converter produces the same item fields as MinerU's own Content List V1 renderer:

| `structured_content` block | content list item |
| --- | --- |
| `doc_title` / `paragraph_title` (`level`) | `text` with `text_level` |
| `text` | `text` |
| `list` (Markdown list) | `list` with `list_items`, markers removed |
| `ref_text` | `list` with `sub_type: ref_text` |
| `index` | `index` with `list_items` |
| `equation` | `equation` with `text` (LaTeX), `text_format: latex`, `img_path` |
| `table` (HTML body) | `table` with `table_body`, `table_caption`, `table_footnote`, `img_path` |
| `image` | `image` with `img_path`, `image_caption`, `image_footnote`, optional `content` |
| `chart` | `chart` with `content`, `chart_caption`, `chart_footnote`, `img_path` |
| `code` (fenced) | `code` with the fence removed in `code_body`, `code_caption`, `code_footnote` |
| `header` / `footer` / `page_number` / `aside_text` / `page_footnote` | the same type, with `text` |
| any other type | the same type, with its `content` as `text` |

`bbox` is scaled from the 0-1 floats of structured content to the 0-1000 integers of the content list, which matches the `MINERU_BBOX_ATTRIBUTES` default. Relative `image_source` values are percent-decoded so that they name the extracted file. A `structured_content.json` that is not UTF-8 JSON, or has no `pages` list, fails the parse instead of producing an empty document.

## Cache

For `v1`, the raw-bundle options signature covers the mode, tier, OCR mode and page range. The manifest records the endpoint. A change to any of these re-parses the document. Bundles parsed in `local` or `official` mode do not match `v1` (the API mode is part of the cache check), so switching modes re-parses once.
