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
