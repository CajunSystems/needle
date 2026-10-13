# Needle: a pluggable hybrid search toolkit

**Status:** M1 to M4 implemented; M5's developer-experience steps (HTTP API, Python client, Spring Boot
starter) are done (see [Milestone status](#milestone-status)). Everything else is a proposal.

## 1. Goal

A drop-in search library. Add a dependency, point it at your documents, and get modern retrieval:
**BM25 + dense vectors, fused**, with an optional graph layer and an optional agentic "deep" mode
for hard queries. Every stage is a replaceable interface.

Non-goals: being a distributed search cluster, a vector database for 100M+ vectors, or a full
RAG/LLM framework. Needle returns ranked, explainable passages; what you do with them is up to you.

## 2. Design principles

1. **Hybrid by default.** BM25 and vector search fail in different ways (exact identifiers vs.
   paraphrase). Fusing them with Reciprocal Rank Fusion is the best quality per unit of complexity
   and needs no tuning.
2. **Fast path first, agents as escalation.** A normal query is hybrid -> rerank and returns in
   milliseconds. The slow agentic loop runs only when asked (`deep`) or when confidence is low (`auto`).
3. **Graph is an add-on, not the core.** Full LLM entity/community extraction is expensive at ingest
   time and mostly helps multi-hop and corpus-level questions. The default graph is cheap
   (document -> section -> chunk hierarchy, cross-references, entity co-occurrence); LLM-built
   knowledge graphs are a plugin that must prove itself in the eval harness.
4. **Explainable.** Every result carries the rank it had in each retriever, and every query returns a
   timing trace, so "why did this come back?" is answerable.
5. **Embedded first.** One Lucene index (postings + HNSW) on local disk. No separate vector DB,
   search cluster or cache to run.
6. **Pluggable via small SPIs**, not a framework: plain interfaces, constructor injection, optional
   `ServiceLoader` discovery.

## 3. Language choice

**Java core; Python and others as clients.**

- Lucene gives production-grade BM25, analyzers, HNSW and filtered kNN in one library; it is the
  engine under Elasticsearch, OpenSearch and Solr. Python equivalents are wrappers or services.
- The JVM makes "drop in" literal: a library jar, a CLI, or a container, with no extra moving parts.
- The ML ecosystem lives in Python, so rerankers/embedders are reached through SPIs (HTTP/gRPC
  sidecars, ONNX in-process) and a generated Python client wraps the server.
- Virtual threads (Java 21) suit I/O-heavy agent loops.

## 4. Architecture

```
Ingest:  Source -> Parser -> Chunker -> Enricher -> Embedder -> IndexWriter
                                         (entities, links, metadata)

Query:   Query -> Rewriter -> +- BM25 (Lucene)  -+
                              +- Vector (HNSW)  -+-> Fusion (RRF) -> Graph expand -> Reranker -> Results
                                                               ^
                                   Agent loop (deep mode): plan -> retrieve -> judge -> refine
```

### SPIs (package `dev.needle.api.spi`)

| SPI | Responsibility | Shipped in M1 |
|---|---|---|
| `DocumentSource` | Produce documents (filesystem, git, S3, ...) | `FileSystemSource` |
| `Chunker` | Split documents into passages | `RecursiveChunker` |
| `Embedder` | Text -> vector (separate query/document paths for prefix-sensitive models) | `HashingEmbedder`, `OpenAiCompatibleEmbedder`, `OnnxEmbedder` |
| `Fuser` | Merge ranked lists from retrievers | `ReciprocalRankFusion` |
| `Reranker` | Re-score candidates (cross-encoder, LLM) | no-op default, `HttpReranker` |
| `QueryRewriter` | Extra queries and a hypothetical answer before retrieval | `AnthropicQueryRewriter` |
| `AgentPolicy` | Judge a deep search's passages; ask for follow-up searches | `AnthropicAgentPolicy` |
| *Planned:* `Enricher`, `IndexStore` | | |

Pipelines are configured in code (`Needle.builder()`); a `needle.yaml` declarative config is planned.

### Modules

| Module | Responsibility |
|---|---|
| `needle-api` | Data model and SPI interfaces. No dependencies. |
| `needle-core` | `Needle` facade, Lucene index (BM25 + HNSW in one index), RRF, default chunker |
| `needle-ingest` | Sources, HTML-to-Markdown conversion, and the `FileParser` hook for other formats |
| `needle-embed` | Embedder implementations and remote-model clients (`HttpReranker`) |
| `needle-tika` | PDF, Office, OpenDocument, RTF and EPUB via Apache Tika, as Markdown. Optional: ~45 MB of dependencies |
| `needle-onnx` | In-process inference: WordPiece tokenizer, pinned model cache, `OnnxEmbedder`. Optional, and the only module with a native dependency |
| `needle-eval` | Labelled-query evaluation: recall@k, nDCG@k, MRR@k, latency percentiles; works with any search function |
| `needle-cli` | `needle index` / `needle query` / `needle eval` (shaded runnable jar) |
| *Planned:* `needle-rerank`, `needle-graph`, `needle-agent`, `needle-server`, `needle-py` | |

## 5. Milestones

| | Scope |
|---|---|
| **M1 - useful core** | Lucene hybrid index, RRF, recursive chunker, metadata filters, upsert/delete, OpenAI-compatible + offline embedders, CLI, search trace |
| **M2 - quality** | Reranker SPI + ONNX cross-encoder, **ONNX in-process embedder** (zero-key semantic default), eval harness (recall@k, nDCG, MRR), query rewriting, structure-aware (Markdown/HTML) chunking, Tika parsing |
| **M3 - graph** | Hierarchy + link graph, neighbour expansion; an LLM entity extractor was measured and deferred |
| **M4 - agent** | `fast`/`deep`/`auto` modes, sufficiency judge, budgets, MCP server |
| **M5 - ecosystem** | REST/gRPC server, Python client + LangChain/LlamaIndex adapters, Spring Boot starter, more connectors |

### Milestone status

**M5 is delivered for developers first:** (1) an HTTP API, `needle serve` - *done*; (2) a Python client
that talks to it and can start a local server - *done*; (3) a Spring Boot starter - *done*. OCR (Docling and
similar) comes after.

Notes from M5 (3):

- **Spring Boot 4.1.1, the latest stable line**, pinned per artifact in the starter rather than by importing
  Boot's BOM, which would also move the versions the other modules resolve. One module (auto-configuration
  and starter together), as there is nothing else to separate.
- **Properties for the common case, beans for the rest:** `needle.*` covers the index, embedder, chunker,
  reranker and directories to index at startup; an application's own `Embedder`, `Reranker`, `Chunker`
  or `QueryRewriter` bean replaces the configured one (and nothing is built for what it replaces), and an
  `AgentPolicy` bean adds `DeepSearch`.
- **Optional modules stay optional:** `needle-onnx`, `needle-embed`, `needle-tika` and `spring-boot-health`
  are optional dependencies, reached only when present (checked on the application's class loader).
  `embedder=auto` is ONNX when `needle-onnx` is there and keyword search otherwise; asking for a module that
  is absent fails at startup with the dependency to add.
- **Lifecycle:** the `Needle` bean and the components built from properties are closed with the context
  (index lock, ONNX sessions); `needle.sources` with a read-only index, or a missing source, fails rather
  than doing nothing.
- **Not a quality change, not measured.** Tested with `ApplicationContextRunner` (beans, overrides, absent
  modules, health, sources, lock release) and a real `SpringApplication` that finds the auto-configuration
  through `AutoConfiguration.imports` and indexes its sources before it is ready.

Notes from M5 (2):

- **A thin client over the HTTP API,** `clients/python` (`needle-search`, Python 3.9+, `httpx` only): typed,
  frozen results (`Hit.content` is the context when asked for, else the chunk), sync and asyncio clients
  with the same methods, and only the arguments the caller sets are sent, so the server's documented
  defaults apply. Not on PyPI: publishing waits for a decision on the name and the account.
- **`Needle.local(index)` starts `needle serve` on a free port** from the jar (`jar=` or `NEEDLE_JAR`) and
  stops it with SIGTERM when the client closes, so the index lock is released. It waits for the server's
  "serving ... on" line; a server that fails to start raises with its own last message ("No index at
  ..."), and a missing jar or `java` says what to install.
- **Errors are `NeedleError`** with the HTTP status (`None` when unreachable) and the server's message; an
  unreachable server's message says how to start one.
- **Tested** with an in-process transport (no Java) and against the real jar, which CI builds, on Python
  3.9 and 3.13: search, read, health, writes, a read-only server refusing a write, a failed start, and the
  index lock released after close. Not a quality change, not measured.


Notes from M5 (1):

- **The JDK's HTTP server and Jackson, nothing new:** a virtual thread per request, `needle-server` depends
  only on core and ingest. JSON with `snake_case` fields, versioned under `/v1/`, documented in
  `docs/api.md`.
- **Developer-facing errors:** unknown fields are named (and the known ones listed), an explicit `rerank`,
  `rewrite` or `depth` the server cannot honour is refused, wrong methods and paths say what exists. 4xx for
  the caller's mistakes, 409 when the index cannot serve the request as it stands.
- **Safe defaults:** read-only unless `--writable`; loopback only unless a token is set; constant-time token
  comparison; 16 MB body limit. A read-only server refreshes before each request (as the MCP server does),
  so `needle index` can run alongside it.
- **Not a quality change, not measured.** Tested over real HTTP (`NeedleHttpServerTest`) and by hand against
  the uv index, including a clean stop on SIGTERM that releases the index lock.

**M4 is delivered in steps, eval first:** (1) `deep` mode: an `AgentPolicy` judges each round's passages
and asks for follow-up searches, under a budget - *done*; (2) `auto`, escalating to `deep` only when the
fast path looks unsure - *done*; (3) an MCP server exposing search as a tool - *done*. M4 is complete.

Notes from M4 (3):

- **The official MCP Java SDK** (`io.modelcontextprotocol.sdk`, 2.0.1, Reactor underneath) in its own module,
  `needle-mcp`, rather than a hand-written JSON-RPC loop: protocol versions (2024-11-05 to 2025-11-25),
  argument validation against the tool schema and the lifecycle come with it. About 4 MB in the CLI jar.
- **Two read-only tools, no write tools.** `search` exposes the request options an agent can use well (mode,
  filters, links, context, grouping, and `depth` when the server has an agent); `read_document` returns a
  whole document, joined without the heading paths and overlaps chunking repeats, cut at `max_chars` with
  a note. Results are plain text: the document id, then the passage. Indexing stays with `needle index`.
- **A long-running read-only index refreshes itself** before each call (`Needle.refresh`), so an indexer
  can run alongside. If the directory was rebuilt with a different embedder, vector size or link setting
  and the refresh sees it, calls fail with "reopen it" instead of searching mismatched vectors.
- **Errors are tool results** (`isError`), so an agent can correct an argument and go on; stdout carries
  only protocol messages.
- **Not a quality change, not measured:** it serves the same searches as the CLI. Tested at the protocol
  level over piped stdio and by hand with the real index and embedder.

Notes from M4 (2):

- **The signal: do the keyword and the vector search, each alone, rank the fused top document first?** If
  both do, the fast result stands; otherwise the query goes deep. Two one-document searches, a few
  milliseconds, no model. It needs HYBRID; other modes are refused.
- **Chosen on one set, measured on the other.** Before looking at results, four signals were defined
  (overlap of the two retrievers' top fives, agreement on the top page, the fused score margin, the worse
  of the two retrievers' ranks for the fused top page) with 14 thresholds, and the rule fixed: on the
  single-page set, the highest nDCG@10 with at most half the queries escalated. Simulated from the M4 (1)
  per-query results, "worse rank > 1" won (34% escalated, 78% of deep's nDCG@10 gain; agreement on the top
  page alone, 31% and 70%). The multi-page set was not used to choose.
- **Held out (multi-page), real runs:** 21 of 29 queries escalated (72%); nDCG@10 0.788 -> 0.907 (+0.120
  [+0.056, +0.194], 15 / 2), `answer@10` 0.486 -> 0.606 (+0.121 [+0.029, +0.227], 7 / 1); against
  always-deep with the same judgements, nDCG@10 -0.017 [-0.042, +0.002] and `answer@10` -0.034 [-0.086,
  +0.000]. A separate `--auto` run: 1.45 API calls and p50 3.4 s per query (deep: 1.8 and 3.4 s), nDCG@10
  0.934. Single-page (chosen there, so optimistic): 12 of 35 escalated, nDCG@10 +0.093 [+0.032, +0.165]
  (9 / 1), 0.66 calls per query, p50 9 ms.
- **What it does and does not do:** it sets the escalation rate by difficulty (34% of single-page lookups,
  72% of multi-page questions). Within the multi-page set it picks little better than chance: a random 21
  of 29 gives nDCG@10 0.881 against the rule's 0.903, both simulated on the M4 (1) run's judgements. A signal that finds the hard
  queries among hard ones would need more than retriever agreement.



Notes from M4 (1):

- **`DeepSearch` is a loop around ordinary searches,** not a new pipeline: round 1 searches the query, the
  policy judges the kept passages plus up to 10 new ones, and its follow-up queries (at most 3, not
  rewritten again) are searched in the next round. It stops when the policy says the kept passages answer
  the question, after 3 rounds, after 60 s, or when every follow-up was already searched. The policy
  sees the passages afresh each round, so it can drop one it kept before; implementations can be
  stateless.
- **Each round is a plain search of its own query,** so with a reranker a follow-up round reranks against
  the follow-up query, not the question. That is intended: a follow-up looks for a missing part, and
  scoring it against the whole question would push back the passages it was written to find. The question
  decides the order through the policy's kept list.
- **`eval` caches judgements by their inputs,** so a `+context+deep` column reuses the `+deep` column's
  judgements: context then changes only the text, as it should, rather than adding a second set of LLM
  variance (about 0.03 nDCG@10 between runs) and a second set of API calls.
- **The final ranking is the policy's kept passages, in its order, then every other passage found,** fused
  with RRF over all rounds' searches. Scores are the fused ones; order, not score, is the ranking, and a
  kept hit carries a `kept` stage rank.
- **Failures:** a refused or cut-off judgement (`Decision.ABSTAIN`) ends the search with what was found and
  is named in the trace (`judgeN:abstained`); API and network errors fail the search. This is the same
  rule as query rewriting.
- **Measured** (HYBRID, Haiku 5.5, paired bootstrap 95% CIs, better / worse). Multi-page, released code:
  nDCG@10 0.788 -> 0.917 (+0.129 [+0.061, +0.206], 19 / 3), `answer@10` 0.486 -> 0.713 (+0.227
  [+0.112, +0.351], 13 / 1) at the same `chars@10`. Two earlier runs, on a build that differed only in the
  trace and in stopping when every follow-up was a repeat, gave nDCG@10 0.942 and 0.933 and `answer@10`
  0.675 and 0.739: judgements vary by about 0.03 nDCG@10 and 0.06 `answer@10` from run to run.
  Single-page (earlier build): nDCG@10 0.828 -> 0.960 (+0.132 [+0.056, +0.208], 17 / 2). 1.7-1.9 API
  calls and p50 3.4 s per query, against 5 ms for the fast path. On the first multi-page run, judging
  the first search alone gave +0.073 [+0.016, +0.128] and no `answer@10` gain; the follow-up searches
  added +0.081 [+0.025, +0.150] and all of the `answer@10` gain. Opus 5.5 was no better (+0.002
  [-0.032, +0.044]) and slower, so Haiku is the default. Nothing was tuned on the sets: the budget (3
  rounds, 3 queries, 10 passages, 2,000 characters each) and the prompt were set before the first run and
  not changed.
- **Caveats:** the sets are small and were labelled by the author with an LLM drafting, so an LLM judge
  may agree with the labels more readily than a human reader would; Claude knows uv, though the prompt tells it
  to judge from the passages alone; one corpus. The `auto` step has to show that most of this gain can be
  had while escalating a minority of queries.

**M3 is delivered in steps, eval first:** (1) multi-page eval set and `answer@k` - *done*; (2) context
per hit (neighbours, section) - *done*; (3) following links between pages - *done*; (4) incoming links and
the document/section hierarchy as ranking signals - *measured, not shipped* (see below); (5) an LLM entity
extractor - *prototyped and measured, deferred* (see below). M3 closes with context and link-following.

Notes from M3 (5), entities:

- **Prototype, not a module:** Haiku 5.5 extracted up to 15 canonical entities per chunk (commands, flags,
  files, settings, named concepts) for all 821 chunks of the uv docs (368k input / 97k output tokens). At
  search time the top 10 candidates' entities, weighted by IDF, ranked the chunks of *other* pages that
  share them, as one more RRF list at 0.25 (the links weight, reused, not tuned). The control was the same
  list built from backticked identifiers in the text, which needs no LLM.
- **Neither moved ranking.** HYBRID nDCG@10, difference to the same search without the entity list
  (paired bootstrap 95% CI; queries better / worse). Baselines: HYBRID 0.828 single-page, 0.788
  multi-page; HYBRID with links 0.888 and 0.831 (the "links on" rows are measured against these).

  | | single-page (35 q) | multi-page (29 q) |
  |---|---|---|
  | LLM entities | -0.003 [-0.009, +0.002], 1 / 2 | -0.000 [-0.010, +0.012], 2 / 6 |
  | LLM entities, links on | -0.003 [-0.008, +0.001], 2 / 2 | +0.003 [-0.006, +0.014], 2 / 4 |
  | backtick control | -0.002 [-0.008, +0.002], 1 / 2 | -0.005 [-0.013, +0.003], 1 / 5 |
  | backtick control, links on | -0.002 [-0.006, +0.001], 1 / 2 | -0.002 [-0.009, +0.003], 1 / 5 |

  LLM entities against the control, same condition: single-page -0.001 [-0.002, +0.000] (0 / 1) and
  -0.001 [-0.002, +0.000] with links (1 / 2); multi-page +0.005 [-0.005, +0.018] (3 / 3) and +0.005
  [+0.000, +0.015] with links (1 / 0). On the multi-page set the LLM's entities are about half a point of
  nDCG@10 better than regex-found identifiers (up to 1.8 points within the CIs); on the single-page set
  they are no better. Neither beats the search without the list. answer@10 did not change. The
  list does contribute (it brings pages such as the features overview into a top 10), but the pages that
  share a candidate's entities are mostly already found by BM25 and vectors, which match those same
  names. The sets are small and self-labelled, on one corpus.
- **To reproduce:** the prompt asked for "the specific things [the passage] is about or refers to, such as
  tools, commands, command-line flags, files, environment variables, settings, packages, standards and
  named concepts", by canonical name, at most 15, as a JSON array; entities were lowercased except
  all-caps names. The control took inline code spans of up to 40 characters outside fenced blocks. At search
  time (prototype code, not in the repository): each entity of the top 10 fused candidates got the weight
  log(chunks / chunks containing it), summed over the candidates that have it; every chunk of another page
  scored the sum of the weights of the entities it shares; the 50 best formed the list, fused at 0.25
  after the other lists (and after the links list, when on).
- **Deferred:** the plugin (SPI, index fields, extraction cache, CLI) would be substantial work with no
  measured gain on this corpus. Entities may still pay off where text matching cannot connect pages
  (aliases, entities across languages, tables), and for corpus-level questions, which these sets do not
  ask; a set with such questions would come first.

Notes from M3 (4), two graph signals that did not earn a place:

- **Incoming links** (the pages that link to the best candidates, as one more RRF list at the same 0.25 as
  outgoing links, the chunk holding the link, at most 1 or 3 linking pages per candidate page) **lowered
  ranking quality.** HYBRID with outgoing links as the baseline, nDCG@10 with 1 per page: single-page
  0.888 -> 0.841 (-0.046 [-0.084, -0.013]; 1 query better, 10 worse), multi-page 0.831 -> 0.799
  (-0.032 [-0.062, -0.005]; 2 better, 7 worse); with 3 per page -0.038 [-0.081, -0.004] (3/8) and
  -0.029 [-0.057, -0.004] (3/7). answer@10 on the multi-page set did not move (+0.003 [-0.052, +0.060]).
  LEXICAL and SEMANTIC fell too. A page that links to the answer mentions the topic in passing; it is
  rarely an answer itself. The weight was not tuned: only a weight lower than 0.25 could make the list
  harmless, and harmless is not a reason to ship it.
- **Parent evidence from the hierarchy** (rank each document, or each section, by the summed fused score of
  its candidate chunks and add that order as a 0.25 list) **changed nothing measurable.** HYBRID nDCG@10,
  by document: +0.003 [-0.005, +0.012] single-page (3/2), +0.009 [-0.000, +0.024] multi-page (3/1); by
  section: +0.000 and +0.002 [-0.006, +0.009]. Grouping by document already takes each page's best chunk,
  and on pages this size one strong chunk is the evidence. The hierarchy stays in use where it did help:
  section context per hit (M3 (2)) and anchors landing on sections (M3 (3)).
- Both are 29- and 35-query self-labelled sets on one corpus; a null or negative result here does not rule
  either signal out on a corpus with a different link structure, and the code to retry them is small.
  What shipped from this step is a fix found on the way: a long links list no longer counts as "a
  retriever has more", which could make a grouped search fetch deeper once for nothing.

Notes from M3 (3):

- **Links are stored per chunk at index time** (resolved Markdown links, with anchors), and the index
  records that it has link data. An older index refuses link-following rather than following a partial
  graph.
- **The linked pages are one more ranked list in RRF, weighted 0.25,** ordered by the rank of the linking
  candidate. At weight 1 they displaced the top match (HYBRID recall@1 0.529 -> 0.481 on the single-page
  set); at 0.25 HYBRID nDCG@10 rose on both sets (+0.044 [+0.010, +0.080] multi-page, +0.060
  [+0.022, +0.106] single-page). The weight was picked from {1, 0.5, 0.25} on these sets, so the gain is
  optimistic; another corpus has to confirm it before link-following becomes a default.
- **It needs two retrievers.** With LEXICAL or SEMANTIC alone the effect is mixed, and LEXICAL recall@1 on
  the single-page set drops, because one quarter-weight list can still outrank a single retriever's top.
- All 94 anchored links in the uv docs land on a heading: anchors are matched by the MkDocs/GitHub slug of
  a chunk's innermost heading.

Notes from M3 (2):

- **Context is added after ranking, to the returned hits only,** so it cannot change recall or nDCG; it
  changes what a reader (a person, an LLM) gets. It is opt-in per request, not a default: more text is not
  free for the consumer.
- **`chars@k` is reported next to `answer@k`,** because returning more text trivially finds more answers;
  improvements are read at equal text, where section and neighbours are about even.
- **Measured (29 queries, self-labelled):** HYBRID answer@5 0.486 -> 0.704 with one neighbour
  (CI [+0.115, +0.339]; 13 queries better, 0 worse) at 2.5x the text, 0.672 with the section
  (CI [+0.092, +0.299]; 12 better, 0 worse) at 2.1x. The ceiling for one chunk per page was 0.871; context lifts that ceiling rather than ranking.

**M2 is delivered as several PRs, eval harness first** so every later change can be measured:
(1) eval harness - *done*; (2) reranking pipeline: `rerankDepth`, remote HTTP reranker, `eval` with/without
rerank - *done*; (3a) in-process ONNX **embedder** - *done*; (3b) ONNX cross-encoder reranker - *done*; (4a) structure-aware
chunking - *done*; (4b) Tika parsing - *done*; (4c) query rewriting - *done*.

Notes from (4c):

- **`QueryRewriter` is an SPI in `needle-api`**: a rewrite is a list of extra queries plus an optional
  hypothetical answer. `Needle` searches the original and every rewrite with each retriever and fuses all
  lists with the same RRF, unweighted (as in RAG-Fusion); the reranker scores against the original query.
  The hypothetical answer is embedded with `embedDocuments`, so asymmetric embedders treat it as a passage.
- **The Claude implementation is its own module, `needle-anthropic`**, on the official Java SDK (Kotlin
  stdlib and OkHttp come with it, so it stays out of the core). Structured output fixes the response shape;
  for Opus, `fallbacks: "default"` lets the API re-run a request a safety classifier declines on another
  model (Haiku has no server-side fallback). Low effort.
- **Default model Claude Haiku 5.5, Opus 5.5 one flag away** (`--rewrite-model claude-opus-5-5`,
  `AnthropicQueryRewriter.OPUS`). Haiku keeps most of the gain at about 1/40 of the price and 1.6x less
  latency; Opus rewrites somewhat better (table below). Both are documented in the README.
- **Failures:** a refused or truncated response means "no rewrite" and the search goes on; an API or
  network error fails the search, like a reranker error, rather than silently degrading.
- **Off by default, and it stays off.** It works, but it costs one API call per query (2.5 s with Haiku,
  3.9 s with Opus), against the "fast path first" principle. It fits the M4 `deep` mode; a faster model
  should be measured before it is offered for interactive search.
- **Measured (small, self-labelled, and Claude knows uv):** uv docs, 35 queries, ONNX embedder, HYBRID:

  | | baseline | Haiku 5.5 | Opus 5.5 |
  |---|---|---|---|
  | nDCG@10 | 0.828 | 0.937 [+0.045, +0.182] | 0.970 [+0.065, +0.220] |
  | MRR@10 | 0.837 | 0.971 [+0.052, +0.226] | 0.986 [+0.050, +0.250] |
  | recall@5 | 0.929 | 0.981 [+0.000, +0.124] | 0.981 [+0.000, +0.124] |
  | rewriting, s/query | - | 2.5 | 3.9 |

  Brackets are paired bootstrap 95% CIs of the difference from the baseline; the nDCG@10 and MRR@10 gains
  stay above zero after Bonferroni over nine comparisons, for both models. On nDCG@10, Haiku improved 15
  queries and hurt 3, Opus 17 and 3. Haiku - Opus nDCG@10 is -0.032 [-0.072, +0.006] (Opus better on 8
  queries, Haiku on 2): probably a real but small gap that 35 queries cannot confirm. LEXICAL and SEMANTIC
  gain similarly. With Opus and no hypothetical answer, HYBRID nDCG@10 is 0.935, so most of the gain comes
  from the rewritten queries (separate API calls, so the split is approximate). Claude's prior knowledge of
  uv likely helps, the hypothetical answer most of all; a corpus it has not seen is needed to size that.

Notes from (4b):

- **Tika's XHTML goes through the same HTML-to-Markdown converter**, so Word heading styles drive
  heading-aware chunking with no Tika-specific chunking code. PDFs rarely carry headings and fall back to
  size-based chunks.
- **Parsing is treated as handling untrusted input.** OCR and external-program parsers are excluded
  (both would launch processes if the tools are installed), embedded documents are not parsed, and size,
  output and time limits turn pathological files into skips with a reason. A timeout cannot always stop
  a Tika parser thread; process isolation (Tika's fork parser or tika-server) is the fix if that becomes
  a problem in practice.
- **`FileParser` is a small hook in `needle-ingest`, not a new SPI in `needle-api`**: only
  `FileSystemSource` needs it so far. It becomes an SPI when a second source (S3, git) wants parsers.
- **Jackson is managed through its BOM** at Tika's version (2.22.1): Tika brought a newer
  `jackson-core` than our `jackson-databind`, and mixed Jackson versions fail at runtime.
- **The CLI binds SLF4J and Log4j to no-op loggers**; otherwise every run printed provider warnings.
  Libraries leave logging to the application.
- Not measured for retrieval quality: this step makes formats readable rather than changing ranking.
  Extraction is covered by tests on generated Word, PDF and Excel files.

Notes from (4a):

- **Markdown is the common structured format.** HTML is converted to Markdown on read, so one
  heading-aware chunker serves both, and Tika (4b) can emit the same headings from its XHTML for PDF and
  Office files.
- **Chunks carry their heading path in the text, not only in metadata**, so BM25 and the embedder both see
  it: section text rarely repeats its headings' words.
- **Structure-aware chunking lives in `needle-core`** next to `RecursiveChunker`, whose splitting it
  reuses for oversized blocks. The M1 note that further chunkers go in `needle-ingest` was about avoiding
  a cycle, and core needs nothing from ingest. jsoup (HTML) stays in `needle-ingest`.
- **The CLI defaults to `--chunker auto`; the library default is unchanged.** Re-indexing replaces a
  document's chunks, so switching is safe for existing indexes.
- **Measured (small, self-labelled):** uv docs, 63 pages, 35 queries labelled before the runs. HYBRID
  recall@5 0.814 -> 0.929 (paired bootstrap 95% CI [+0.03, +0.21]), LEXICAL recall@5 0.790 -> 0.843
  ([+0.01, +0.11]); no query worse. Bonferroni-corrected for the six comparisons, both intervals reach
  zero ([+0.000, +0.257] and [+0.000, +0.129]): suggestive, not established. nDCG@10 gains within noise;
  SEMANTIC flat. 45% more chunks. Set and steps in `docs/eval/`. A larger, independently
  labelled Markdown set is needed before claiming more; the gain is plausibly the heading path in the
  chunk text, which an ablation (path in metadata only) would confirm.

Notes from (3b):

- **Default reranker is ms-marco-MiniLM-L6-v2**, because it is BERT WordPiece: the tokenizer from (3a)
  covers it unchanged (same vocabulary as bge-small). Stronger multilingual rerankers (bge-reranker,
  Jina v2, mxbai) use SentencePiece/XLM-R tokenizers; they stay reachable through the HTTP reranker until
  a second tokenizer earns its place in the eval.
- **Pair encoding matches the reference exactly**, including `longest_first` truncation, and the Java
  logits match onnxruntime in Python to 1e-3, so ranking differences can only come from the model.
- **Scores are raw logits**, the model's declared activation; they are only compared within one list.
- **Measured on SciFact: inconclusive.** HYBRID (bge-small) nDCG@10 0.705 -> 0.710 with rerank depth 50,
  300 queries; paired bootstrap 95% CI [-0.024, +0.034]. No metric moved significantly (nDCG@1, MRR@10
  and recall@10 intervals also span zero), and the set can only detect about 0.04 nDCG@10, so a gain of
  up to ~0.03 is not ruled out. p50 latency 5.5 ms -> 2.3 s on 2 CPU threads (both excluding ~10 ms of
  query embedding). The index used default chunking (1,000 chars), which split abstracts into ~2 chunks,
  so the reranker read fragments. The reranker stays opt-in. Next to measure: whole-abstract chunks,
  depths 10/20, a larger WordPiece cross-encoder (MiniLM-L12), and web-style queries.
- **`NEEDLE_ONNX_THREADS`** caps ONNX Runtime's threads. The default, one per core, is fastest but
  ran a laptop hot for the whole 20-minute SciFact index build.

Notes from (3a):

- **Tokenization is pure Java, not a binding.** The Rust `tokenizers` library reaches the JVM through DJL,
  whose native coverage is narrower than ONNX Runtime's (no Intel macOS build since 0.29.0). A WordPiece
  implementation is a few hundred lines and is tested for exact parity with the reference on the awkward
  cases (accents, CJK, combining marks, over-long words, line breaks, no-break spaces, format characters),
  so the module needs one native dependency rather than two.
- **ONNX Runtime is pinned to 1.23.0**, the last release that publishes `osx-x64` natives; 1.25+ cannot
  load on an Intel Mac at all. CI runs the current release on Linux as well, so the pin stays a
  packaging decision rather than an assumption that newer versions still work.
- **Models are downloaded, not bundled**, at a pinned commit with per-file SHA-256. A jar cannot
  reasonably carry 127 MB, and an index is only searchable by the model that wrote it, so weights moving
  under a branch would corrupt existing indexes.
- **`onnx` is opt-in, not yet the default.** Making it the default would mean a first `needle index`
  silently downloading 127 MB. The default flips once the download and cache paths have seen real use.

M1 is implemented. Deviations from the original plan, with reasons:

- **No ONNX embedder in M1 (delivered in M2).** It needed a tokenizer implementation and a model
  distribution decision (bundle vs. download), which are recorded under
  [Milestone status](#milestone-status). Semantic search also works with any OpenAI-compatible endpoint
  (OpenAI, Ollama, vLLM, ...), and `HashingEmbedder` remains the zero-download option that captures
  *lexical overlap only*, not meaning.
- **No REST server (moved to M5).** Library-first was the agreed direction; a server is a thin wrapper.
- **`RecursiveChunker` lives in `needle-core`**, not `needle-ingest`, so the facade has a working
  default without a module cycle. (`MarkdownChunker` joined it in M2; see the notes from (4a).)
- **Vectors are limited to 1024 dimensions.** Lucene's HNSW format rejects larger vectors. Use
  models that support shortened output (e.g. OpenAI v3 `dimensions`) or smaller models. An
  `IndexStore` SPI is the planned escape hatch for other engines.

## 6. Quality bar

- Zero-config trial: `needle index ./docs` then `needle query "..."` works with no keys (BM25 +
  hashing embedder). Real semantics now also need no key - `--embedder onnx` runs a model in-process -
  but still cost one ~127 MB download, so it is opt-in until that is the default.
- Latency target for `fast` mode: p95 < 200 ms on ~1M chunks, single node (to be measured with the
  M2 eval/benchmark harness; **not yet validated**).
- Index safety: an index records its vector dimensionality and its embedder's fingerprint (model, size,
  prefixes) and refuses to open with a different one, for writing or reading, rather than returning
  meaningless results. Indexes built before fingerprints were recorded are checked on size only.

## 7. Risks

- **Lucene HNSW at very large scale** (100M+ vectors) trails dedicated vector DBs. Acceptable for the
  "drop-in for most apps" target; `IndexStore` SPI is the escape hatch.
- **Embedder/model changes** require re-indexing. Both a different size and a different model of the
  same size are detected through the stored embedder fingerprint. A custom `Embedder` that does not
  override `fingerprint()` is checked on size only, as are indexes built before fingerprints existed.
- **Graph extraction cost.** Mitigated by making it opt-in and incremental.
- **Scope creep.** M1+M2 are the product. Graph and agent layers must demonstrate gains in the eval
  harness before becoming defaults.
