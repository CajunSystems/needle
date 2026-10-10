package dev.needle.core.rewrite;

import dev.needle.api.spi.QueryRewriter;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * Decorator that remembers rewrites (bounded LRU), so repeating a query - as an evaluation does across
 * modes and warm-up passes - costs one rewriter call instead of many, and every pass sees the same rewrite.
 */
public final class CachingQueryRewriter implements QueryRewriter {

    private final QueryRewriter delegate;
    private final Map<String, Rewrite> cache;

    public CachingQueryRewriter(QueryRewriter delegate, int maxEntries) {
        this.delegate = delegate;
        this.cache = new LinkedHashMap<>(16, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<String, Rewrite> eldest) {
                return size() > maxEntries;
            }
        };
    }

    @Override
    public Rewrite rewrite(String query) {
        Rewrite cached;
        synchronized (cache) {
            cached = cache.get(query);
        }
        if (cached == null) {
            cached = delegate.rewrite(query);
            synchronized (cache) {
                cache.put(query, cached);
            }
        }
        return cached;
    }
}
