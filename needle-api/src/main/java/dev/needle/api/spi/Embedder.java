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

    float[] embedQuery(String query);

    List<float[]> embedDocuments(List<String> texts);
}
