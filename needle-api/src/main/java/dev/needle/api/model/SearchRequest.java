package dev.needle.api.model;

import java.util.Map;
import java.util.Objects;

/**
 * @param query   free-text query
 * @param topK    number of hits to return
 * @param mode    retrieval mode
 * @param filters exact-match metadata filters (all must match)
 */
public record SearchRequest(String query, int topK, SearchMode mode, Map<String, String> filters) {

    public SearchRequest {
        Objects.requireNonNull(query, "query");
        Objects.requireNonNull(mode, "mode");
        if (topK < 1) {
            throw new IllegalArgumentException("topK must be >= 1");
        }
        filters = filters == null ? Map.of() : Map.copyOf(filters);
    }

    public static SearchRequest of(String query) {
        return new SearchRequest(query, 10, SearchMode.HYBRID, Map.of());
    }

    public SearchRequest withTopK(int k) {
        return new SearchRequest(query, k, mode, filters);
    }

    public SearchRequest withMode(SearchMode m) {
        return new SearchRequest(query, topK, m, filters);
    }

    public SearchRequest withFilters(Map<String, String> f) {
        return new SearchRequest(query, topK, mode, f);
    }
}
