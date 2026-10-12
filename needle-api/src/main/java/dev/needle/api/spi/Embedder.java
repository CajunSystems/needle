package dev.needle.api.spi;

import java.util.List;

/**
 * Turns text into dense vectors. Query and document embedding are separate because many
 * models (e5, bge, ...) expect different prefixes for each side.
 * Implementations must be thread-safe.
 */
public interface Embedder {

    /** Vector dimensionality. Must be stable for the lifetime of an index. */
    int dimensions();

    /**
     * Identifies the vectors this embedder produces: the model plus anything else that changes them
     * (prefixes, a requested size, the hashing scheme). An index records it and refuses an embedder with a
     * different one, because vectors from two models are not comparable even when their sizes match.
     * Must be cheap (no network or model calls). Null, the default, means unknown: nothing is checked.
     */
    default String fingerprint() {
        return null;
    }

    float[] embedQuery(String query);

    List<float[]> embedDocuments(List<String> texts);
}
