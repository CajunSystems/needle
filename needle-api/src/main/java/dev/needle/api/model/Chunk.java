package dev.needle.api.model;

import java.util.Map;
import java.util.Objects;

/** A retrievable passage of a {@link Document}. Chunk ids must be unique across the index. */
public record Chunk(String id, String docId, int ordinal, String text, Map<String, String> metadata) {

    public Chunk {
        Objects.requireNonNull(id, "id");
        Objects.requireNonNull(docId, "docId");
        Objects.requireNonNull(text, "text");
        metadata = metadata == null ? Map.of() : Map.copyOf(metadata);
    }
}
