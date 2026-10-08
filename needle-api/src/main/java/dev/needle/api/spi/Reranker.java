package dev.needle.api.spi;

import dev.needle.api.model.Hit;
import java.util.List;

/** Re-scores fused candidates, typically with a cross-encoder. */
public interface Reranker {

    List<Hit> rerank(String query, List<Hit> candidates, int limit);

    /** Keeps the incoming order. */
    static Reranker noop() {
        return (query, candidates, limit) ->
                candidates.size() <= limit ? candidates : List.copyOf(candidates.subList(0, limit));
    }
}
