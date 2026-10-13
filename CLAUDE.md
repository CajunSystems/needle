# Needle: notes for Claude

Needle is a **pluggable hybrid search library for the JVM** (Java 21, Maven multi-module): BM25 and dense
vectors on one embedded Lucene index, fused with Reciprocal Rank Fusion, with optional reranking, query
rewriting, per-hit context, a deep (agentic) search and an MCP server. **M1** (useful core), **M2**
(quality: rerankers, in-process ONNX embedder, eval harness, structure-aware chunking, Tika parsing, query
rewriting), **M3** (graph: per-hit context, link-following) and **M4** (agent: `deep` and `auto` search, an
MCP server) are done; **M5**'s developer-experience steps (HTTP API, Python client, Spring Boot starter) are
done; OCR is next.
`docs/PROPOSAL.md` holds the design, the milestone status and, in its "Notes from" sections, why each step
was built the way it was. Read those before changing a step's behaviour.

## Build & test

```bash
./mvnw verify                          # full reactor + tests (no Maven install needed)
./mvnw -pl needle-core -am install     # one module and what it depends on
NEEDLE_ONNX_TEST=download ./mvnw verify   # also run the model-backed tests (downloads ~220 MB once)
```

Model-backed tests (`needle-onnx`) skip when the models are not cached under `~/.needle/models`; CI sets
`NEEDLE_ONNX_TEST=download` so they always run there. `NEEDLE_ONNX_THREADS` caps ONNX Runtime's threads.
The CLI jar is `needle-cli/target/needle.jar` after `./mvnw package`.

## Architecture (where things live)

- `needle-api`: the model (`Document`, `Chunk`, `Hit`, `SearchRequest`, `HitContext`, `Trace`) and the SPIs
  (`Embedder`, `Reranker`, `QueryRewriter`, `AgentPolicy`, `Chunker`, `Fuser`, `DocumentSource`). Keep public
  signatures working: add record components with the old constructors kept, add SPI methods as defaults.
- `needle-core`: `Needle` (the facade and the search pipeline: rewrite, embed, retrieve, fuse, follow
  links, rerank, context), `LuceneIndex` (postings + HNSW in one index, commit data for vector size and embedder
  fingerprint), chunkers (`RecursiveChunker`, `MarkdownChunker`, `FormatAwareChunker`), RRF,
  `ContextExpander`, `MarkdownLinks` and `LinkFollower` (links between documents), `CachingQueryRewriter`,
  `agent.DeepSearch` (search, judge, search again, around ordinary searches; `searchAuto` escalates only
  when the keyword and vector searches disagree on the top document).
- `needle-ingest`: `FileSystemSource`, `HtmlToMarkdown`, the `FileParser` hook.
- `needle-embed`: OpenAI-compatible embedder, `HashingEmbedder` (offline, lexical only), HTTP reranker,
  `CachingEmbedder`. Plain `java.net.http` + Jackson.
- `needle-onnx`: in-process embedder and cross-encoder with ONNX Runtime and a WordPiece tokenizer;
  models are pinned by revision and SHA-256. The only native dependency.
- `needle-tika`: PDF/Office/OpenDocument/RTF/EPUB parsing through Tika, converted to Markdown.
- `needle-anthropic`: `AnthropicQueryRewriter` and `AnthropicAgentPolicy` on the official Anthropic Java
  SDK (Haiku 5.5 by default), sharing client setup and error mapping in `Calls`.
- `needle-mcp`: `NeedleMcpServer`, the `search` and `read_document` tools over stdio on the official MCP
  Java SDK; `SearchTools` holds the tool logic without the protocol.
- `needle-server`: `NeedleHttpServer` (JSON over HTTP on the JDK server, `docs/api.md`); `Api` holds the
  operations without HTTP.
- `needle-spring-boot-starter`: `NeedleAutoConfiguration` (Spring Boot 4) from `NeedleProperties`
  (`needle.*`); optional modules are reached only through `OptionalModules`.
- `clients/python`: `needle-search`, the Python client for the HTTP API (`httpx`; `Needle.local` starts
  `needle serve` from the jar). Tests: `pytest clients/python`, with `NEEDLE_JAR` set for the integration
  tests.
- `needle-eval`: metrics (`recall`, `ndcg`, `mrr`, `answer@k`, `chars@k`), `Evaluator`, `EvalQuery`.
- `needle-cli`: `index`, `query`, `eval` (picocli), shaded into `needle.jar`; `--deep` and `--auto` on `query` and `eval`; `mcp` and `serve` serve an index.

Optional capabilities with heavy or networked dependencies live in their own module (`onnx`, `tika`,
`anthropic`, `mcp`, `server`, `spring-boot-starter`), so `needle-core` stays small.

## Key invariants

- **An index only works with the embedder that built it.** It records the vector size and the embedder's
  `fingerprint()` and refuses a different one, on writable and read-only opens. An index from before
  fingerprints stays size-checked and is never given one after the fact. A fingerprint must cover
  everything that changes the vectors and must be cheap (no network or model calls).
- **Features that depend on index data refuse an index without it,** rather than working partially: link
  following needs the `needle.links` commit flag that new indexes record.
- **Opening an existing index writes nothing by itself,** and a read-only open takes no lock and writes
  nothing, so queries can run alongside an indexer.
- **Failures are explicit.** In the CLI a bad flag, a mismatched index or an API error is a one-line
  message and exit 2, never a stack trace. A flag that has no effect in the given combination is refused,
  not ignored. Nothing silently degrades into a result that looks clean; the documented exceptions are
  HYBRID falling back to LEXICAL on an index without vectors, a refused or cut-off query rewrite
  searching the original query, and a refused or cut-off deep-search judgement ending the search with
  what it found (named in the trace).
- **Files are untrusted input.** Parsing excludes OCR and external-process parsers, does not parse
  embedded documents, and turns oversized, slow or pathological files into skips with a reason. An
  interrupt, too many stuck parses, or a class-loading or JVM error stops the run instead of being
  reported as one unreadable file (out-of-memory and stack overflow are reported per file, with the cause).
- **The default path needs no key and no network.** Remote embedders, rerankers and the query rewriter
  are opt-in. Default to the fast path; slow or text-heavy stages (rewriting, context) are per-request
  options.
- **Ranking stages and reading stages are separate.** Context is added after ranking and reranking, so it
  cannot change recall or nDCG; within a search, the reranker always scores against that search's query,
  never a rewrite (a deep search's follow-up rounds are searches of their own queries).
- **The MCP server writes only protocol messages to stdout,** and returns tool failures as error results
  rather than ending the session.
- **The HTTP server is read-only and loopback-only by default;** another address needs a token. API
  errors are JSON with a 4xx status and a message that says what to change.
- **Resources are released:** index locks (a failed open must release `write.lock`), ONNX sessions,
  HTTP clients, Tika's worker threads.

## Measuring changes (the bar for anything that claims to improve quality)

- Eval sets live in `docs/eval/` with steps to reproduce: `uv-docs-0.8.0.jsonl` (35 single-page queries)
  and `uv-docs-0.8.0-multipage.jsonl` (29 multi-page queries with answer phrases). Queries and labels are
  written **before** the runs they measure, and their caveats (self-labelled, small) are stated.
- A quality claim in the docs states its set, the paired-bootstrap 95% CI of the difference, how many
  queries got better and worse, and the caveats. Absolute baselines carry no CI; differences do.
- Read `answer@k` together with `chars@k`: more text finds more answers trivially.
- A parameter chosen by looking at an eval set (a weight, a threshold) makes the gain on that set
  optimistic: say which values were tried and that the set was used to choose.
- A change that cannot be measured on an existing set either adds one (labelled first) or says plainly
  that it is not measured.

## Conventions

- Match the surrounding code: comment density, naming, idioms. Javadoc explains why, not what.
- Tests come with every change; a test must test what its name claims.
- Commit messages and PR descriptions explain the reasoning and the measured result; review fixes go in
  a follow-up commit on the same PR, with a reply on each review comment.
- Never commit user documents or anything derived from them; test fixtures are generated or synthetic.
- Apache-2.0 (`LICENSE`, `NOTICE`). A new dependency's license must be compatible; the CLI build lists the
  bundled ones in `META-INF/THIRD-PARTY.txt` and fails on a forbidden one (`excludedLicenses` in
  `needle-cli/pom.xml`). junrar (UnRAR license) is excluded in `needle-tika`.

## CI

- `.github/workflows/build.yml`: `./mvnw verify` on Linux x64 (pinned and current ONNX Runtime) and
  macOS arm64, with the model-backed tests.
- The `python` job in `build.yml` builds the jar and runs the Python client's tests on Python 3.9 and 3.13.
- `.github/workflows/claude-code-review.yml`: an automatic review on every PR, against this file. Its
  summary comment ends with `<!-- needle-claude-review -->`, and the job fails when no such comment is
  posted, so a skipped review shows red. The action only runs when the workflow file matches `main`, so
  a PR that changes it gets no review (red) until it merges.
- `.github/workflows/claude.yml`: answers `@claude` mentions in issues and PRs. Any comment that contains
  the handle, even inside backticks, starts a run; refer to it as "the mention workflow" in prose.
