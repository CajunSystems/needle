# Needle

Pluggable hybrid search for Java: **BM25 + vector similarity, fused with Reciprocal Rank Fusion**,
on a single embedded Lucene index. See [docs/PROPOSAL.md](docs/PROPOSAL.md) for the design and roadmap.

Requires Java 21 and Maven.

## Library

```java
try (Needle needle = Needle.builder()
        .indexDir(Path.of(".needle"))                       // omit for in-memory
        .embedder(OpenAiCompatibleEmbedder.builder()        // omit for BM25-only
                .baseUrl("http://localhost:11434/v1")       // e.g. Ollama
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
mvn package
alias needle='java --enable-native-access=ALL-UNNAMED -jar needle-cli/target/needle.jar'

needle index ./docs                      # BM25 + offline hashing embedder (lexical overlap, not semantics)
needle query "disk full error" --explain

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

## Modules

`needle-api` (model + SPIs) · `needle-core` (Lucene index, RRF, `Needle` facade) · `needle-ingest`
(sources) · `needle-embed` (embedders) · `needle-cli`.

## Limits (M1)

- Vectors up to 1024 dimensions (Lucene HNSW limit).
- No built-in neural embedder yet; use an OpenAI-compatible endpoint (ONNX planned for M2).
- Chunk sizes are in characters, not tokens. Plain-text sources only (txt, md, html, csv, json, ...).
