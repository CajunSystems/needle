package dev.needle.api.model;

public enum SearchMode {
    /** BM25 + vector similarity, fused. Falls back to lexical when no embedder is configured. */
    HYBRID,
    /** BM25 only. */
    LEXICAL,
    /** Vector similarity only. */
    SEMANTIC
}
