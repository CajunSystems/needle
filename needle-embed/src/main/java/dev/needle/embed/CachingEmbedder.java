package dev.needle.embed;

import dev.needle.api.spi.Embedder;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Decorator that remembers query embeddings (bounded LRU), so repeating a query - as an evaluation
 * does across modes and warm-up passes - costs one embedding call instead of many. Document
 * embedding is passed through uncached.
 */
public final class CachingEmbedder implements Embedder {

    private final Embedder delegate;
    private final Map<String, float[]> cache;

    public CachingEmbedder(Embedder delegate, int maxEntries) {
        this.delegate = delegate;
        this.cache = new LinkedHashMap<>(16, 0.75f, true) {
            @Override
            protected boolean removeEldestEntry(Map.Entry<String, float[]> eldest) {
                return size() > maxEntries;
            }
        };
    }

    @Override
    public int dimensions() {
        return delegate.dimensions();
    }

    @Override
    public String fingerprint() {
        return delegate.fingerprint();
    }

    @Override
    public float[] embedQuery(String query) {
        float[] cached;
        synchronized (cache) {
            cached = cache.get(query);
        }
        if (cached == null) {
            cached = delegate.embedQuery(query);
            synchronized (cache) {
                cache.put(query, cached);
            }
        }
        return cached.clone(); // callers get their own copy
    }

    @Override
    public List<float[]> embedDocuments(List<String> texts) {
        return delegate.embedDocuments(texts);
    }
}
