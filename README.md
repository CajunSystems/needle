# Needle

Pluggable hybrid search for Java: **BM25 + vector similarity, fused with Reciprocal Rank Fusion**,
on a single embedded Lucene index. See [docs/PROPOSAL.md](docs/PROPOSAL.md) for the design and roadmap.

Requires Java 21. Build with the bundled wrapper (`./mvnw`) - no Maven install needed.

## Library

```java
try (Needle needle = Needle.builder()
        .indexDir(Path.of(".needle"))                       // omit for in-memory
        .embedder(OpenAiCompatibleEmbedder.builder()        // or OnnxEmbedder.createDefault(),
                .baseUrl("http://localhost:11434/v1")       // or omit for BM25-only
                .model("nomic-embed-text").dimensions(768).build())
        .build()) {

    needle.index(new Document("doc-1", "Lucene provides BM25 and HNSW search.",
            Map.of("team", "search")));

    SearchResult result = needle.search(
            SearchRequest.of("vector search").withTopK(5).withFilters(Map.of("team", "search")));

    for (Hit hit : result.hits()) {
        System.out.println(hit.chunk().docId() + " " + hit.score() + " " + hit.stageRanks());
    }
}
```

Re-indexing a document id replaces it. `SearchMode.LEXICAL` / `SEMANTIC` / `HYBRID` (default) select
the retrievers; every result carries its rank per retriever and the result has a per-stage timing trace.

`Needle.builder().readOnly(true)` opens an existing index for searching only (no write lock, no commits).

Swap any stage by implementing an interface from `dev.needle.api.spi`
(`Chunker`, `Embedder`, `Fuser`, `Reranker`, `DocumentSource`) and passing it to the builder.

## CLI

```bash
./mvnw package
alias needle='java --enable-native-access=ALL-UNNAMED -jar needle-cli/target/needle.jar'

needle index ./docs                      # BM25 + offline hashing embedder (lexical overlap, not semantics)
needle query "disk full error" --explain

# real semantic search with no API key: a model runs in-process (see below)
needle index ./docs --embedder onnx
needle query "how do I rotate api keys" --embedder onnx

# real semantic search with any OpenAI-compatible server
needle index ./docs --embedder openai --embed-url http://localhost:11434/v1 \
       --embed-model nomic-embed-text --embed-dims 768
needle query "how do I rotate keys" --embedder openai --embed-url http://localhost:11434/v1 \
       --embed-model nomic-embed-text --embed-dims 768
```

Use the same embedder options for `index` and `query`. Re-running `index` updates documents by path;
add `--prune` to also remove documents that no longer exist on disk (only for an index dedicated to that
source). `query` opens the index read-only, so it never blocks on, or conflicts with, a running `index`.
OpenAI `text-embedding-3-*` models default to `--embed-dims 1024` to fit Lucene's limit.

## In-process embeddings (no API key)

`--embedder onnx` runs a real sentence-transformer inside the JVM with ONNX Runtime: no key, no sidecar
and no network call at query time. This is the setting to reach for when `hashing` is too weak and you
do not want to depend on a hosted endpoint.

```bash
needle index ./docs --embedder onnx
needle query "how do I rotate api keys" --embedder onnx
```

```java
try (OnnxEmbedder embedder = OnnxEmbedder.createDefault()) {       // bge-small-en-v1.5, 384 dims
    Needle needle = Needle.builder().indexDir(dir).embedder(embedder).build();
}
```

The default model is [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (384 dimensions,
~127 MB). The first run downloads it to `~/.needle/models` and prints progress; later runs read it from
there and need no network. Needle pins the model's commit and the SHA-256 of every file, so the weights
behind an index cannot change under you - a download that does not match is refused and nothing is
cached. Override the location with `$NEEDLE_CACHE_DIR`, mirror with `$HF_ENDPOINT`, or set
`$NEEDLE_OFFLINE=1` to fail rather than download. For air-gapped machines, copy a prepared directory and
pass `--onnx-model-dir`.

Unlike the other embedders, `OnnxEmbedder` holds a native session, so close it when you are done (the
CLI does). Tokenization is a pure-Java WordPiece implementation, tested for exact parity with Hugging
Face `tokenizers`, so there is no second native library to install.

On a 2019 Intel i7 laptop this embeds a short passage in ~6 ms. On a labelled set of 12 paraphrase
queries over 12 documents, moving from `hashing` to `onnx` took SEMANTIC nDCG@10 from 0.471 to 0.903 and
recall@1 from 0.083 to 0.833, with search latency unchanged. Measure it on your own data with
`needle eval` before trusting any of those numbers.

## Reranking

A reranker re-scores the best fused candidates with a cross-encoder, which is usually the biggest single
quality gain over plain hybrid retrieval. Any Cohere/Jina/vLLM-style `/rerank` endpoint works:

```bash
export RERANK_API_KEY=...
needle query "rotate api keys" --reranker http --rerank-url https://api.jina.ai/v1/rerank \
       --rerank-model jina-reranker-v2-base-multilingual --rerank-depth 50
```

```java
Needle.builder().indexDir(dir).embedder(embedder)
        .reranker(HttpReranker.builder().url(url).model(model).apiKey(key).build())
        .rerankDepth(50)          // fused candidates sent to the reranker (never fewer than topK)
        .build();
```

`needle eval ... --reranker http ...` reports every mode with and without the reranker (`HYBRID`,
`HYBRID+rerank`) from one index snapshot, so you can see whether reranking earns its latency and cost on
your data. Any `Reranker` implementation can be plugged in the same way. Hugging Face TEI's `/rerank` uses
a different request shape and is not supported (Cohere, Jina and vLLM are).

Per request, `SearchRequest.withRerank(false)` skips the reranker, and `withGroupByDocument(true)` returns
one hit (the best chunk) per document, retrieving deeper when long documents would otherwise fill the page.

## Measuring quality

Label some queries with the documents that should answer them (document id = the path `needle query` prints),
then compare modes on your own data:

```jsonl
{"id": "q1", "query": "rotate api keys", "relevant": ["security/keys.md"]}
{"id": "q2", "query": "ERR_4521", "relevant": {"runbooks/disk.md": 2, "faq.md": 1}}
```

```bash
needle eval queries.jsonl --show-misses --json report.json   # use the same embedder flags as `index`
```

This prints recall@k, nDCG@k, MRR@k and p50/p95 latency side by side for LEXICAL, plus SEMANTIC and HYBRID
when the index has vectors (modes that cannot really run are refused rather than silently falling back).
Labels are checked against the index first, so a wrong path fails loudly instead of scoring 0. Latency is
measured on a normal top-k query after a per-mode warm-up (`--warmup`, default 1) and excludes query
embedding, which is done once per query up front and reported separately.
Judgments are per document (chunk hits are collapsed to their document). From Java, `Evaluator.run(label,
needle::search, queries, mode)` works with any search function. Use it before and after every change.
A handful of queries is a smoke test; tens to hundreds of realistic queries are needed to trust differences.

## Modules

`needle-api` (model + SPIs) · `needle-core` (Lucene index, RRF, `Needle` facade) · `needle-ingest`
(sources) · `needle-embed` (embedders, remote reranker) · `needle-onnx` (in-process ONNX embedding;
optional, and the only module with a native dependency) · `needle-eval` (metrics and evaluator) ·
`needle-cli`.

## Limits

- Vectors up to 1024 dimensions (Lucene HNSW limit).
- Chunk sizes are in characters, not tokens. Plain-text sources only (txt, md, html, csv, json, ...).
- `needle-onnx` pins ONNX Runtime 1.23.0, the last release with Intel macOS (`osx-x64`) native
  libraries. CI also runs the current release on Linux, so the pin stays a packaging choice.
- The ONNX cross-encoder reranker is still to come; `--reranker http` covers remote ones today.
