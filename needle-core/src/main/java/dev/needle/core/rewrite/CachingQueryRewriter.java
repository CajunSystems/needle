package dev.needle.core.rewrite;

import dev.needle.api.spi.QueryRewriter;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CompletionException;

/**
 * Decorator that remembers rewrites (bounded LRU), so repeating a query - as an evaluation does across
 * modes and warm-up passes - costs one rewriter call instead of many, and every pass sees the same rewrite.
 * Concurrent requests for the same query share one call. Failures are not cached.
 */
public final class CachingQueryRewriter implements QueryRewriter {

    private record Key(String query, boolean hypotheticalAnswer) {}

    private final QueryRewriter delegate;
    private final Map<Key, CompletableFuture<Rewrite>> cache;

    public CachingQueryRewriter(QueryRewriter delegate, int maxEntries) {
        this.delegate = delegate;
        this.cache = new LinkedHashMap<>(16, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<Key, CompletableFuture<Rewrite>> eldest) {
                return size() > maxEntries;
            }
        };
    }

    @Override
    public Rewrite rewrite(String query, boolean hypotheticalAnswer) {
        Key key = new Key(query, hypotheticalAnswer);
        CompletableFuture<Rewrite> mine = new CompletableFuture<>();
        CompletableFuture<Rewrite> existing;
        synchronized (cache) {
            existing = cache.putIfAbsent(key, mine);
        }
        if (existing != null) {
            try {
                return existing.join();
            } catch (CompletionException e) {
                throw e.getCause() instanceof RuntimeException r ? r : e;
            }
        }
        try {
            Rewrite rewrite = delegate.rewrite(query, hypotheticalAnswer);
            mine.complete(rewrite);
            return rewrite;
        } catch (RuntimeException | Error e) {
            synchronized (cache) {
                cache.remove(key, mine);
            }
            mine.completeExceptionally(e);
            throw e;
        }
    }
}
