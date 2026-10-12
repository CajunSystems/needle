# Needle HTTP API (v1)

`needle serve -i <index> --embedder <same as indexing>` serves an index as JSON over HTTP, by default on
`http://127.0.0.1:7700`. The Python client uses this API; any language can.

- Bodies are JSON, field names `snake_case`. An unknown field is an error that names it, not ignored.
- Errors: a non-2xx status and `{"error": "message"}`. 400 bad request, 401 missing or wrong token, 403
  write on a read-only server, 404 unknown document or endpoint, 405 wrong method, 409 the index cannot serve
  the request as it stands (e.g. it was replaced), 413 body over 16 MB, 500 anything else.
- Auth: with `--token` (or `NEEDLE_TOKEN`), every request needs `Authorization: Bearer <token>`. Binding to
  anything but loopback (`--host 0.0.0.0`) is refused without a token.
- Read-only unless started with `--writable`. A read-only server sees what `needle index` commits while
  it runs.
- Document ids contain slashes (`guide/install.md`), so they go in the `id` query parameter, URL-encoded.

## `GET /v1/health`

```json
{"status": "ok", "version": "0.1.0", "documents": 63, "chunks": 821, "semantic": true,
 "embedder": "onnx:bge-small-en-v1.5@...", "links": true, "writable": false,
 "rerank": false, "rewrite": false, "deep": false}
```

`semantic`: the index has vectors and the server an embedder. `rerank` / `rewrite` / `deep`: the server was
started with a reranker, a query rewriter, an agent (`--deep`).

## `POST /v1/search`

| field | type | default | |
|---|---|---|---|
| `query` | string | required | |
| `top_k` | integer 1-100 | 10 | |
| `mode` | `hybrid` / `lexical` / `semantic` | `hybrid` | `hybrid` falls back to `lexical` on an index without vectors |
| `filters` | object of strings | `{}` | exact metadata matches |
| `one_per_document` | boolean | `true` | at most one hit per document |
| `follow_links` | boolean | `false` | needs an index with link data |
| `context` | `"none"` / `"neighbours"` / `"section"`, or `{"mode", "neighbours", "max_chars"}` | none | text around each hit |
| `rerank` | boolean | on if the server has a reranker | `true` without one is an error |
| `rewrite` | boolean | on if the server has a rewriter | `true` without one is an error |
| `depth` | `fast` / `deep` / `auto` | `fast` | `deep` and `auto` need a server started with `--deep` |
| `explain` | boolean | `false` | adds per-hit `ranks` and the stage `trace` |

```json
{"hits": [{"document": "concepts/cache.md", "chunk": "concepts/cache.md#4", "ordinal": 4, "score": 0.0325,
           "text": "Caching > Clearing the cache\n\n...", "context": "...", "metadata": {"format": "markdown"},
           "ranks": {"lexical": 1, "semantic": 3}}],
 "trace": [{"name": "lexical", "ms": 1.2, "results": 50}, ...]}
```

`context` is present only when asked for; `ranks` and `trace` only with `explain`. In a `context` object,
`mode` defaults to `neighbours`, `neighbours` to 1 and `max_chars` to 4000; `neighbours` is refused with
another mode and `max_chars` with mode `none`.

## `GET /v1/documents`

`{"documents": ["concepts/cache.md", ...]}`, sorted.

## `GET /v1/document?id=...`

`{"id", "text", "chunks", "metadata"}`: the whole document, joined without the heading paths and overlaps
chunking repeats.

## `PUT /v1/document?id=...` (writable servers)

`{"text": "...", "metadata": {...}, "format": "markdown" | "html" | "text"}`. `format` defaults from the id:
`.md` / `.markdown` is Markdown, `.html` / `.htm` HTML (converted to Markdown, its `<title>` kept as
`title` metadata), anything else text; extensions match ignoring case. Replaces the document if it exists.
Empty text is refused (DELETE removes a document). Returns `{"id", "chunks"}`.

## `DELETE /v1/document?id=...` (writable servers)

`{"id", "deleted": true}`; 404 if there is no such document.
