package dev.needle.api.model;

import java.util.Map;
import java.util.Objects;

/** A unit of source content to index. Re-indexing a document with the same id replaces it. */
public record Document(String id, String text, Map<String, String> metadata) {

    public Document {
        Objects.requireNonNull(id, "id");
        Objects.requireNonNull(text, "text");
        if (id.isBlank()) {
            throw new IllegalArgumentException("document id must not be blank");
        }
        metadata = metadata == null ? Map.of() : Map.copyOf(metadata);
    }

    public Document(String id, String text) {
        this(id, text, Map.of());
    }
}
