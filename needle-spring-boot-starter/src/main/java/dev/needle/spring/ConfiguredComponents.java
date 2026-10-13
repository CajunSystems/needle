package dev.needle.spring;

import dev.needle.api.spi.Embedder;
import dev.needle.api.spi.Reranker;

/**
 * The embedder and reranker built from properties (either may be null: none configured), held by one bean so
 * Spring closes them (ONNX sessions, HTTP clients) when the context closes.
 */
public final class ConfiguredComponents implements AutoCloseable {

    private final Embedder embedder;
    private final Reranker reranker;

    /**
     * Builds the embedder, then the reranker. If the reranker fails, the embedder is closed here: no bean holds
     * it yet, so nothing else would release its native session.
     */
    static ConfiguredComponents build(java.util.function.Supplier<Embedder> embedder,
            java.util.function.Supplier<Reranker> reranker) {
        Embedder built = embedder.get();
        try {
            return new ConfiguredComponents(built, reranker.get());
        } catch (RuntimeException e) {
            if (built instanceof AutoCloseable c) {
                try {
                    c.close();
                } catch (Exception suppressed) {
                    e.addSuppressed(suppressed);
                }
            }
            throw e;
        }
    }

    ConfiguredComponents(Embedder embedder, Reranker reranker) {
        this.embedder = embedder;
        this.reranker = reranker;
    }

    public Embedder embedder() {
        return embedder;
    }

    public Reranker reranker() {
        return reranker;
    }

    @Override
    public void close() throws Exception {
        try {
            if (embedder instanceof AutoCloseable c) {
                c.close();
            }
        } finally {
            if (reranker instanceof AutoCloseable c) {
                c.close();
            }
        }
    }
}
