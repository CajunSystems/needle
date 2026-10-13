# needle-search: Python client for Needle

Hybrid (BM25 + vector) search over your documents, from Python. Needle runs on the JVM; this client talks
to `needle serve` over HTTP, or starts one for you.

```bash
pip install ./clients/python          # from a checkout of the needle repository (not on PyPI yet)
```

## Quick start

Index once with the CLI, then search from Python:

```bash
java -jar needle.jar index ./docs -i ./my-index --embedder onnx
export NEEDLE_JAR=$PWD/needle.jar      # or pass jar=... below
```

```python
from needle_search import Needle

with Needle.local("./my-index") as needle:       # starts `needle serve` on a free port, stops it on exit
    for hit in needle.search("pin the python version", top_k=3):
        print(hit.document, round(hit.score, 4))
        print(hit.content[:200])
```

`Needle.local` needs Java 21+ and the jar (`./mvnw package` builds `needle-cli/target/needle.jar`). The
`embedder` argument (default `"onnx"`) must be the one the index was built with; `args=["--reranker",
"onnx"]` passes extra `needle serve` flags. The local server listens on loopback without a token unless you
pass `token=`; `NEEDLE_TOKEN` in your environment is not passed on to it.

Against a server you run yourself (`needle serve -i ./my-index --embedder onnx`):

```python
needle = Needle("http://127.0.0.1:7700", token=None)
```

## Searching

```python
from needle_search import Context

result = needle.search(
    "how do I keep the cache small in CI",
    top_k=5,                       # default 10
    mode="hybrid",                 # "lexical" for exact words and identifiers, "semantic" for meaning
    filters={"team": "docs"},      # exact metadata matches
    context="neighbours",          # or "section", or Context("neighbours", neighbours=2, max_chars=2000)
    follow_links=True,             # also rank pages the best results link to
    explain=True,                  # per-hit ranks and the stage trace
)
for hit in result:
    hit.document, hit.chunk, hit.score, hit.text, hit.context, hit.metadata, hit.ranks
    hit.content                    # the context if asked for, else the chunk text
result.trace                       # [Stage(name, ms, results), ...] with explain=True
```

Arguments left unset take the server's defaults. `rerank`, `rewrite` and `depth` (`"deep"` or `"auto"`, an
LLM judging the results and searching again) apply when the server was started with `--reranker`,
`--rewriter` or `--deep`; asking for one it does not have is an error that says which flag to add.

## Documents

```python
needle.documents()                       # ["guide/install.md", ...]
needle.document("guide/install.md")      # DocumentText(id, text, chunks, metadata), the whole document
needle.health()                          # Health(documents=..., chunks=..., semantic=..., writable=..., ...)

with Needle.local("./my-index", writable=True) as needle:
    needle.put("notes/today.md", "# Today\n\nShip the client.", metadata={"team": "docs"})
    needle.put("page.html", "<h1>Title</h1><p>HTML becomes Markdown.</p>")
    needle.delete("notes/today.md")
```

## Errors

Everything the server refuses raises `NeedleError`, with `status` (the HTTP status, `None` if the server
could not be reached) and the server's message, which says what to change:

```python
from needle_search import NeedleError

try:
    needle.search("x", depth="deep")
except NeedleError as e:
    print(e.status, e)                  # 400 depth deep: this server has no agent (start it with --deep)
```

## Async

```python
from needle_search import AsyncNeedle

async with AsyncNeedle("http://127.0.0.1:7700") as needle:
    result = await needle.search("pin the python version")
```

The HTTP API itself is documented in [docs/api.md](../../docs/api.md).
