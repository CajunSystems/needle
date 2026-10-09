package dev.needle.api.model;

import java.util.Map;
import java.util.Objects;

/**
 * @param query           free-text query
 * @param topK            number of hits to return
 * @param mode            retrieval mode
 * @param filters         exact-match metadata filters (all must match)
 * @param rerank          whether to apply the configured reranker (default true); false skips it for this
 *                        request, which lets one {@code Needle} serve with-and-without comparisons
 * @param groupByDocument return at most one hit (the best chunk) per document, and retrieve deeper if
 *                        needed to find {@code topK} distinct documents (default false: chunk-level hits)
 */
public record SearchRequest(String query, int topK, SearchMode mode, Map<String, String> filters,
                            boolean rerank, boolean groupByDocument) {

    public SearchRequest {
        Objects.requireNonNull(query, "query");
        Objects.requireNonNull(mode, "mode");
        if (topK < 1) {
            throw new IllegalArgumentException("topK must be >= 1");
        }
        filters = filters == null ? Map.of() : Map.copyOf(filters);
    }

    /** Chunk-level request with the configured reranker applied. */
    public SearchRequest(String query, int topK, SearchMode mode, Map<String, String> filters) {
        this(query, topK, mode, filters, true, false);
    }

    public static SearchRequest of(String query) {
        return new SearchRequest(query, 10, SearchMode.HYBRID, Map.of());
    }

    public SearchRequest withTopK(int k) {
        return new SearchRequest(query, k, mode, filters, rerank, groupByDocument);
    }

    public SearchRequest withMode(SearchMode m) {
        return new SearchRequest(query, topK, m, filters, rerank, groupByDocument);
    }

    public SearchRequest withFilters(Map<String, String> f) {
        return new SearchRequest(query, topK, mode, f, rerank, groupByDocument);
    }

    public SearchRequest withRerank(boolean r) {
        return new SearchRequest(query, topK, mode, filters, r, groupByDocument);
    }

    public SearchRequest withGroupByDocument(boolean g) {
        return new SearchRequest(query, topK, mode, filters, rerank, g);
    }
}
